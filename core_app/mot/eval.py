"""
MOT evaluation harness — HOTA / IDF1 / MOTA via the TrackEval library.

This module provides:

  * ``mot_rollout``: run ``SurgicalMOTSystem`` in inference mode over a
    CholecTrack20 validation video, emitting MOTChallenge-format rows
    (``<frame>, <id>, <x>, <y>, <w>, <h>, <conf>, -1, -1, -1``).

  * ``write_mot_txt`` / ``load_mot_txt`` — simple IO helpers for the
    text format expected by ``TrackEval``.

  * ``evaluate_trackeval``: optional wrapper around ``trackeval`` that
    computes the standard HOTA / IDF1 / MOTA metrics. ``trackeval`` is
    imported lazily so it doesn't become a hard requirement for users
    who just want to run inference.

Per-class breakdown is handled by running TrackEval separately on each
tool class (graspers, bipolar, hook, scissors, clipper, irrigator,
specimen bag). The caller is responsible for providing the ground-truth
MOTChallenge files built from CholecTrack20 annotations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .system import SurgicalMOTSystem
from .track import Track


# ---------------------------------------------------------------------- #
# 1. IO helpers                                                           #
# ---------------------------------------------------------------------- #


def write_mot_txt(rows: Sequence[Tuple[int, int, float, float, float, float, float]],
                  path: Path) -> None:
    """
    Write rows in MOTChallenge format.

    Each row: ``(frame_idx, track_id, x, y, w, h, confidence)``.
    Pixel coordinates (caller must de-normalise before writing).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for frame, tid, x, y, w, h, conf in rows:
            f.write(f"{frame},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")


def load_mot_txt(path: Path) -> List[Tuple[int, int, float, float, float, float, float]]:
    rows: List[Tuple[int, int, float, float, float, float, float]] = []
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 7:
                continue
            rows.append(
                (int(parts[0]), int(parts[1]),
                 float(parts[2]), float(parts[3]),
                 float(parts[4]), float(parts[5]),
                 float(parts[6]))
            )
    return rows


# ---------------------------------------------------------------------- #
# 2. Inference rollout                                                    #
# ---------------------------------------------------------------------- #


@torch.no_grad()
def mot_rollout(
    model: SurgicalMOTSystem,
    frames: torch.Tensor,
    clip_len: int = 3,
    img_size: int = 392,
    device: torch.device = torch.device('cuda'),
) -> List[Tuple[int, int, float, float, float, float, float]]:
    """
    Run the model across a sliding window of ``clip_len`` frames and
    collect per-frame active-track snapshots.

    Args:
        model: trained ``SurgicalMOTSystem`` (will be set to eval mode).
        frames: (T, 3, H, W) pre-normalised frame tensor for one video.
        clip_len: length of the sliding window.
        img_size: image height / width (assumed square, pixels) — used
                  to convert normalised cxcywh → pixel (x, y, w, h).
        device: inference device.

    Returns:
        MOTChallenge rows ready for ``write_mot_txt``.
    """
    model.eval()
    model.to(device)
    model.reset_tracker()
    frames = frames.to(device)

    T_total = frames.size(0)
    rows: List[Tuple[int, int, float, float, float, float, float]] = []

    for t in range(T_total):
        # Build a clip of the last ``clip_len`` frames (repeat early ones at start).
        start = max(0, t - (clip_len - 1))
        clip_frames = frames[start : t + 1]
        if clip_frames.size(0) < clip_len:
            pad = clip_frames[:1].expand(clip_len - clip_frames.size(0), -1, -1, -1)
            clip_frames = torch.cat([pad, clip_frames], dim=0)

        clip = clip_frames.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C, T, H, W)

        out = model(current_video=clip, mode='infer')
        for track in out['active_tracks']:
            if track.status == 'tentative':
                continue
            cx, cy, w, h = track.bbox.cpu().tolist()
            x = (cx - 0.5 * w) * img_size
            y = (cy - 0.5 * h) * img_size
            rows.append((t, int(track.id), float(x), float(y), float(w * img_size),
                         float(h * img_size), float(track.score)))

    return rows


# ---------------------------------------------------------------------- #
# 3. TrackEval wrapper (optional)                                         #
# ---------------------------------------------------------------------- #


def evaluate_trackeval(
    gt_dir: Path,
    pred_dir: Path,
    seq_names: Iterable[str],
    metrics: Sequence[str] = ('HOTA', 'IDF1', 'MOTA'),
) -> Dict[str, Dict[str, float]]:
    """
    Thin wrapper around ``trackeval`` computing HOTA / IDF1 / MOTA.

    Requires ``pip install trackeval`` (JonathonLuiten). Raises
    ``RuntimeError`` if not installed.

    Returns:
        ``{sequence: {metric: value}}``. Also includes a ``_OVERALL_``
        key aggregated across sequences.
    """
    try:
        import trackeval  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "trackeval is required for evaluation. Install via: pip install trackeval"
        ) from e

    # Build a minimal TrackEval configuration.
    dataset_cfg = {
        'GT_FOLDER': str(gt_dir),
        'TRACKERS_FOLDER': str(pred_dir),
        'OUTPUT_FOLDER': str(pred_dir / 'eval_out'),
        'SEQ_INFO': {name: None for name in seq_names},
        'CLASSES_TO_EVAL': ['pedestrian'],  # TrackEval default label
        'BENCHMARK': 'surg-mot',
        'SPLIT_TO_EVAL': 'val',
        'INPUT_AS_ZIP': False,
    }
    evaluator = trackeval.Evaluator({
        'LOG_ON_ERROR': None,
        'USE_PARALLEL': False,
        'NUM_PARALLEL_CORES': 1,
        'BREAK_ON_ERROR': True,
        'PRINT_RESULTS': False,
        'PRINT_ONLY_COMBINED': True,
        'DISPLAY_LESS_PROGRESS': True,
    })
    datasets = [trackeval.datasets.MotChallenge2DBox(dataset_cfg)]
    metric_classes = []
    if 'HOTA' in metrics:
        metric_classes.append(trackeval.metrics.HOTA())
    if 'IDF1' in metrics:
        metric_classes.append(trackeval.metrics.Identity())
    if 'MOTA' in metrics:
        metric_classes.append(trackeval.metrics.CLEAR())

    results, _ = evaluator.evaluate(datasets, metric_classes)

    # Flatten into {seq: {metric: value}}.
    out: Dict[str, Dict[str, float]] = {}
    for dataset_name, dataset_results in results.items():
        for seq_name, seq_results in dataset_results.items():
            metric_vals: Dict[str, float] = {}
            for m_name, m_data in seq_results.items():
                # TrackEval reports nested dicts — pull top-level scalar keys.
                if isinstance(m_data, dict):
                    for k, v in m_data.items():
                        if isinstance(v, float):
                            metric_vals[f'{m_name}.{k}'] = v
            out[seq_name] = metric_vals
    return out
