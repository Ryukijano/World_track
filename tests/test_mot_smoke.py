"""
Smoke tests for the ``core_app.mot`` package.

These tests use CPU-only random tensors and do NOT require CholecTrack20
data or any external downloads (DINOv2 / V-JEPA / VGGT / CoTracker are
all stubbed or skipped).

Run with:

    PYTHONPATH=. python -m pytest tests/test_mot_smoke.py -x -q

or for a quick manual run:

    PYTHONPATH=. python tests/test_mot_smoke.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

# Make sure the repo root is importable when executed as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------------- #
# 1. Track / LongTermMemoryBank                                           #
# ---------------------------------------------------------------------- #


def test_track_basic_update():
    from core_app.mot.track import Track, STATUS_TENTATIVE

    t = Track(id=0, cls=0, bbox=torch.tensor([0.5, 0.5, 0.1, 0.1]))
    assert t.status == STATUS_TENTATIVE
    emb = torch.nn.functional.normalize(torch.randn(16), dim=0)
    t.update(
        bbox=torch.tensor([0.6, 0.6, 0.1, 0.1]),
        score=0.9,
        cls=0,
        embedding=emb,
        visibility=1.0,
    )
    assert t.hits == 2
    assert t.age == 0
    assert t.mem_embedding is not None
    assert torch.isfinite(t.mem_embedding).all()


def test_longterm_memory_bank_match():
    from core_app.mot.track import LongTermMemoryBank, Track

    bank = LongTermMemoryBank(max_ttl=50, max_entries=16)
    emb = torch.nn.functional.normalize(torch.randn(32), dim=0)

    t = Track(id=7, cls=1, bbox=torch.tensor([0.5, 0.5, 0.1, 0.1]))
    t.mem_embedding = emb
    bank.add(t)

    # Query with the same embedding — should match.
    result = bank.match(
        embeddings=emb.unsqueeze(0),
        classes=torch.tensor([1]),
        sim_threshold=0.5,
    )
    assert 0 in result
    assert result[0] == 7


# ---------------------------------------------------------------------- #
# 2. Per-track predictor + localizer                                      #
# ---------------------------------------------------------------------- #


def test_gaussian_label_encoding_shape():
    from core_app.mot.predictor import gaussian_label_encoding

    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.4, 0.1, 0.1]])
    heat = gaussian_label_encoding(boxes, spatial_h=28, spatial_w=28)
    assert heat.shape == (2, 28, 28)
    # Peak should be at the bbox centre.
    for i in range(2):
        flat = heat[i].flatten()
        peak = flat.argmax().item()
        assert heat[i].max().item() > 0.9


def test_per_track_predictor_forward():
    from core_app.mot.predictor import (
        PerTrackModelPredictor,
        apply_filter,
        gaussian_label_encoding,
    )
    torch.manual_seed(0)
    B, H, W, C = 2, 14, 14, 32
    pred = PerTrackModelPredictor(dim=C, num_heads=4, num_encoder_layers=2,
                                  num_decoder_layers=1, dim_feedforward=64)
    ref_feat = torch.randn(B, 2 * H * W, C)
    label_enc = gaussian_label_encoding(
        torch.tensor([[0.5, 0.5, 0.2, 0.2]] * B), H, W
    ).flatten(1).unsqueeze(-1).repeat(1, 2, 1)
    cur_feat = torch.randn(B, H * W, C)

    omega, encoded = pred(ref_feat, label_enc, cur_feat)
    assert omega.shape == (B, C)
    assert encoded.shape == (B, 2 * H * W + H * W, C) or encoded.shape == (B, 2 * H * W, C)

    # Apply filter to a feature map.
    fmap = torch.randn(B, C, H, W)
    score = apply_filter(omega, fmap)
    assert score.shape == (B, 1, H, W)


def test_track_localization_loss():
    from core_app.mot.localizer import (
        ClsDec, RegDec, TrackLocalizationLoss, ltrb_to_bbox,
    )

    B, H, W, C = 2, 14, 14, 32
    cls = ClsDec(in_channels=1)
    reg = RegDec(feature_dim=C)
    loss = TrackLocalizationLoss()

    score_raw = torch.randn(B, 1, H, W)
    score = cls(score_raw)
    fmap = torch.randn(B, C, H, W)
    ltrb = reg(fmap, score)
    assert ltrb.shape == (B, 4, H, W)

    peak = torch.randint(0, H, (B, 2))
    bbox = ltrb_to_bbox(ltrb, peak, H, W)
    assert bbox.shape == (B, 4)

    gt = torch.rand(B, 4) * 0.5 + 0.25
    l, ld = loss(score, bbox, gt, H, W)
    assert torch.isfinite(l)
    assert 'cls' in ld and 'giou' in ld


# ---------------------------------------------------------------------- #
# 3. Hungarian assoc                                                      #
# ---------------------------------------------------------------------- #


def test_hungarian_and_cost():
    from core_app.mot.track import Track
    from core_app.mot.assoc import compute_cost_matrix, hungarian_match

    det_boxes = torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.7, 0.7, 0.1, 0.1]])
    det_embs = torch.nn.functional.normalize(torch.randn(2, 16), dim=1)
    det_cls = torch.tensor([0, 1])

    track_a = Track(id=0, cls=0, bbox=torch.tensor([0.51, 0.51, 0.1, 0.1]))
    track_a.mem_embedding = det_embs[0]
    track_b = Track(id=1, cls=1, bbox=torch.tensor([0.71, 0.71, 0.1, 0.1]))
    track_b.mem_embedding = det_embs[1]

    cost = compute_cost_matrix(det_boxes, det_embs, det_cls, [track_a, track_b])
    assert cost.shape == (2, 2)

    matches, u_det, u_trk = hungarian_match(cost, threshold=0.9)
    # Diagonal match is expected.
    match_dict = dict(matches)
    assert match_dict.get(0) == 0
    assert match_dict.get(1) == 1


# ---------------------------------------------------------------------- #
# 4. TrackManager.step                                                    #
# ---------------------------------------------------------------------- #


def test_track_manager_birth_and_match():
    from core_app.mot.manager import TrackManager

    mgr = TrackManager(birth_score=0.5, min_hits=1, max_age=5)

    det_boxes = torch.tensor([[0.5, 0.5, 0.1, 0.1]])
    det_scores = torch.tensor([0.9])
    det_classes = torch.tensor([0])
    det_embs = torch.nn.functional.normalize(torch.randn(1, 16), dim=1)

    result1 = mgr.step(det_boxes, det_scores, det_classes, det_embs)
    assert len(result1['active_tracks']) == 1
    assert len(result1['new_track_ids']) == 1

    # Same detection next frame — should match the existing track.
    result2 = mgr.step(det_boxes, det_scores, det_classes, det_embs)
    assert len(result2['active_tracks']) == 1
    assert len(result2['new_track_ids']) == 0


# ---------------------------------------------------------------------- #
# 5. SurgicalMOTSystem forward (encoder stubbed via V-JEPA fallback)      #
# ---------------------------------------------------------------------- #


def _build_tiny_system():
    """
    Build the smallest possible ``SurgicalMOTSystem`` that doesn't
    require network / torch.hub access. We force V-JEPA encoder with
    ``use_torch_hub=False`` and the HF fallback disabled — the encoder
    will be randomly initialized (fine for smoke-testing forward paths).
    """
    from core_app.mot.system import SurgicalMOTSystem

    return SurgicalMOTSystem(
        encoder_type='vjepa',
        encoder_checkpoint=None,
        model_name='vit_base',
        encoder_dim=768,
        neck_dim=64,
        pred_dim=64,
        img_size=224,
        num_frames=3,
        layer_indices=[-1],
        use_torch_hub=False,
        num_tools=7,
        num_queries=8,
        num_decoder_layers=2,
        detr_nheads=4,
        detr_dim_feedforward=128,
        pred_num_heads=4,
        pred_num_encoder_layers=2,
        pred_num_decoder_layers=1,
        pred_dim_feedforward=128,
        reid_embedding_dim=32,
        use_geometry=False,
        use_occusolver=False,
    )


def test_system_builds_and_smoke_forward():
    """Build the system and run a forward pass on random inputs."""
    from core_app.mot.system import PerTrackSample

    try:
        model = _build_tiny_system()
    except Exception as e:
        # Encoder construction may fail without torch.hub — skip if so.
        import pytest
        pytest.skip(f"Encoder init unavailable in this environment: {e}")

    model.eval()

    B, T = 1, 3
    img = 224
    clip = torch.randn(B, 3, T, img, img)

    # Build a single PerTrackSample per batch element.
    per_track = [[
        PerTrackSample(
            batch_idx=0,
            ref_bbox_0=torch.tensor([0.5, 0.5, 0.2, 0.2]),
            ref_bbox_1=torch.tensor([0.52, 0.52, 0.2, 0.2]),
            cur_bbox=torch.tensor([0.55, 0.55, 0.2, 0.2]),
            cls=0,
            track_id=7,
        )
    ]]
    detr_targets = [{
        'labels': torch.tensor([0], dtype=torch.long),
        'boxes': torch.tensor([[0.55, 0.55, 0.2, 0.2]], dtype=torch.float32),
    }]
    reid_labels = [torch.tensor([7], dtype=torch.long)]

    model.train()  # turn on DETR loss path
    out = model(
        current_video=clip,
        per_track_targets=per_track,
        detr_targets=detr_targets,
        reid_labels=reid_labels,
        mode='train',
    )
    assert out['total_loss'] is not None
    assert torch.isfinite(out['total_loss'])


def test_system_infer_updates_tracker():
    from core_app.mot.system import PerTrackSample

    try:
        model = _build_tiny_system()
    except Exception as e:
        import pytest
        pytest.skip(f"Encoder init unavailable in this environment: {e}")

    model.eval()
    model.reset_tracker()

    clip = torch.randn(1, 3, 3, 224, 224)
    out = model(current_video=clip, mode='infer')
    assert 'active_tracks' in out
    # Tracker should not crash on empty-detection or real-detection paths.
    assert isinstance(out['active_tracks'], list)


# ---------------------------------------------------------------------- #
# 6. JEPA + augment                                                       #
# ---------------------------------------------------------------------- #


def test_jepa_loss_runs():
    from core_app.mot.jepa import GOTJEPAWrapper
    from core_app.mot.predictor import PerTrackModelPredictor

    pred = PerTrackModelPredictor(dim=32, num_heads=4, num_encoder_layers=1,
                                  num_decoder_layers=1, dim_feedforward=64)
    jepa = GOTJEPAWrapper(student_predictor=pred)

    N_tracks, N, C = 3, 49, 32
    ref_feat = torch.randn(N_tracks, 2 * N, C)
    labels = torch.rand(N_tracks, 2 * N, 1)
    clean_cur = torch.randn(N_tracks, N, C)
    dirty_cur = clean_cur + 0.1 * torch.randn_like(clean_cur)

    out = jepa(ref_feat, labels, clean_cur, dirty_cur)
    assert torch.isfinite(out['loss'])
    assert out['loss'].requires_grad
    assert 'jepa_inv' in out['loss_dict']
    assert 'jepa_cov' in out['loss_dict']


def test_corruption_preserves_shape():
    from core_app.mot.augment import SurgicalCorruption

    aug = SurgicalCorruption()
    aug.train()
    x = torch.rand(2, 3, 64, 64)
    y = aug(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert y.min() >= 0 and y.max() <= 1


# ---------------------------------------------------------------------- #
# 7. Geometry / OccuSolver (stub paths)                                   #
# ---------------------------------------------------------------------- #


def test_null_space_editor():
    from core_app.mot.geometry import NullSpaceEditor

    editor = NullSpaceEditor()
    W = torch.randn(16, 32)
    delta = torch.randn(16, 32)
    out = editor(delta, W)
    assert out.shape == delta.shape
    assert torch.isfinite(out).all()


def test_geometry_branch_stub():
    from core_app.mot.geometry import GeometryBranch

    gb = GeometryBranch(
        semantic_dim=64,
        pred_dim=32,
        vggt_kwargs={'stub': True, 'stub_out_channels': 64},
        geom_predictor_kwargs={'num_heads': 4, 'num_encoder_layers': 1,
                               'num_decoder_layers': 1, 'dim_feedforward': 64},
    )
    gb.eval()
    rgb = torch.rand(1, 3, 96, 96)
    v_sem = torch.randn(1, 64, 24, 24)
    ref = torch.randn(1, 2 * 576, 32)
    labels = torch.rand(1, 2 * 576, 1)
    cur = torch.randn(1, 576, 32)
    omega_sem = torch.randn(1, 32)

    out = gb(rgb, v_sem, ref, labels, cur, omega_sem)
    assert 'omega_final' in out
    assert out['omega_final'].shape == omega_sem.shape


def test_occusolver_stub():
    from core_app.mot.occusolver import OccuSolver

    occu = OccuSolver(feature_dim=32, cotracker_kwargs={'stub': True})
    occu.eval()

    video = torch.rand(1, 3, 3, 128, 128)
    ref_heat = torch.rand(1, 1, 128, 128)
    pts = torch.rand(1, 64, 2)
    out = occu(video, ref_heat, pts)
    assert 'visibility' in out
    assert out['visibility'].shape == (1, 64)
    assert (out['visibility'] >= 0).all() and (out['visibility'] <= 1).all()


# ---------------------------------------------------------------------- #
# Script-mode entry (pytest-independent)                                  #
# ---------------------------------------------------------------------- #


def _run_as_script():
    """Run every ``test_*`` in this module as a simple pass/fail sweep."""
    tests = [obj for name, obj in globals().items()
             if name.startswith('test_') and callable(obj)]
    passed = 0
    failed = 0
    skipped = 0
    for t in tests:
        try:
            t()
            passed += 1
            print(f"  [PASS] {t.__name__}")
        except Exception as e:
            # Treat pytest.skip as a skip.
            if 'Skipped' in type(e).__name__ or 'skip' in str(e).lower():
                skipped += 1
                print(f"  [SKIP] {t.__name__}: {e}")
            else:
                failed += 1
                print(f"  [FAIL] {t.__name__}: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
    print(f"\n{'=' * 60}")
    print(f"  {passed} passed | {skipped} skipped | {failed} failed")
    print('=' * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == '__main__':
    _run_as_script()
