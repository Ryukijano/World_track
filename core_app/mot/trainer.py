"""
MOTTrainer — training loop for the Surgical MOT system.

Supports four stages mapped to config key ``meta.stage``:

  * ``stage1_supervised`` — joint supervised training on CholecTrack20
    (``L_det + λ_track · L_track + λ_reid · L_reid``).
  * ``stage2_jepa``       — GOT-JEPA teacher-student predictor
    pretraining (invariance + covariance losses only; teacher frozen).
  * ``stage3_joint``      — load JEPA-pretrained student and fine-tune
    jointly with detection + track + reid losses.
  * ``stage4_full``       — enable VGGT / OccuSolver branches; train
    jointly (detection + track + reid + occusolver + consistency).

Each stage shares the same outer skeleton — only the per-step forward
call and loss composition change. The design follows the existing
``core_app.trainers.world_model_trainer.WorldModelTrainer`` so that
configs and entry points stay familiar.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from ..utils.checkpoint import load_checkpoint, save_checkpoint
from ..utils.metrics import MetricLogger
from .system import SurgicalMOTSystem

_LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Builder helpers                                                         #
# ---------------------------------------------------------------------- #


def build_model_from_config(config: Dict[str, Any]) -> SurgicalMOTSystem:
    """Instantiate ``SurgicalMOTSystem`` from a YAML config dict."""
    model_cfg = config.get('model', {})
    data_cfg = config.get('data', {})
    detr_cfg = config.get('detr', {})
    reid_cfg = config.get('reid', {})
    pred_cfg = config.get('predictor', {})
    track_cfg = config.get('tracker', {})
    stage_cfg = config.get('stage_flags', {})
    loss_cfg = config.get('losses', {})

    return SurgicalMOTSystem(
        # Encoder / neck
        encoder_type=model_cfg.get('encoder_type', 'dinov2'),
        encoder_checkpoint=model_cfg.get('encoder_checkpoint'),
        model_name=model_cfg.get('model_name', 'dinov2_vitb14'),
        encoder_dim=model_cfg.get('encoder_dim', 768),
        neck_dim=model_cfg.get('neck_dim', 256),
        pred_dim=pred_cfg.get('dim', 256),
        img_size=data_cfg.get('img_size', 392),
        num_frames=data_cfg.get('clip_length', 3),
        layer_indices=model_cfg.get('layer_indices', [-1]),
        use_torch_hub=model_cfg.get('use_torch_hub', True),
        # DETR
        num_tools=detr_cfg.get('num_tools', 7),
        num_queries=detr_cfg.get('num_queries', 16),
        num_decoder_layers=detr_cfg.get('num_decoder_layers', 5),
        detr_nheads=detr_cfg.get('nheads', 8),
        detr_dropout=detr_cfg.get('dropout', 0.15),
        detr_class_weight=detr_cfg.get('class_weight', 1.0),
        detr_bbox_weight=detr_cfg.get('bbox_weight', 5.0),
        detr_giou_weight=detr_cfg.get('giou_weight', 2.0),
        detr_focal_alpha=detr_cfg.get('focal_alpha', 0.25),
        detr_focal_gamma=detr_cfg.get('focal_gamma', 2.0),
        # Per-track predictor
        pred_num_heads=pred_cfg.get('num_heads', 8),
        pred_num_encoder_layers=pred_cfg.get('num_encoder_layers', 4),
        pred_num_decoder_layers=pred_cfg.get('num_decoder_layers', 2),
        pred_dim_feedforward=pred_cfg.get('dim_feedforward', 1024),
        pred_dropout=pred_cfg.get('dropout', 0.1),
        # ReID
        reid_embedding_dim=reid_cfg.get('embedding_dim', 256),
        reid_supcon_weight=reid_cfg.get('supcon_weight', 1.0),
        reid_supcon_temperature=reid_cfg.get('supcon_temperature', 0.07),
        reid_cross_consistency_weight=reid_cfg.get('cross_consistency_weight', 0.0),
        reid_dropout=reid_cfg.get('dropout', 0.15),
        # Loss weights
        track_loss_weight=loss_cfg.get('track_weight', 1.0),
        track_cls_weight=loss_cfg.get('track_cls_weight', 1.0),
        track_giou_weight=loss_cfg.get('track_giou_weight', 2.0),
        reid_loss_weight=loss_cfg.get('reid_weight', 0.5),
        # Track manager
        tracker_birth_score=track_cfg.get('birth_score', 0.6),
        tracker_min_hits=track_cfg.get('min_hits', 3),
        tracker_max_age=track_cfg.get('max_age', 30),
        tracker_reentry_ttl=track_cfg.get('reentry_ttl', 300),
        tracker_cost_threshold=track_cfg.get('cost_threshold', 0.7),
        # Stage 4 flags
        use_geometry=stage_cfg.get('use_geometry', False),
        use_occusolver=stage_cfg.get('use_occusolver', False),
    )


# ---------------------------------------------------------------------- #
# MOTTrainer                                                              #
# ---------------------------------------------------------------------- #


class MOTTrainer:
    """Staged trainer for the Surgical MOT system."""

    def __init__(
        self,
        config: Dict[str, Any],
        model: Optional[SurgicalMOTSystem] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        device: str = 'cuda',
    ):
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        self.stage = config.get('meta', {}).get('stage', 'stage1_supervised')
        self.logger = _LOG

        if model is None:
            model = build_model_from_config(config)
        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        # JEPA wrapper is set up lazily in Stage 2.
        self.jepa_wrapper = None
        if self.stage == 'stage2_jepa':
            self._setup_jepa_wrapper()

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        self.output_dir = Path(config.get('meta', {}).get('folder', 'outputs/mot'))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(
            f"MOTTrainer ready | stage={self.stage} | device={self.device} | out={self.output_dir}"
        )

    # --- Stage-specific setup ---------------------------------------- #

    def _setup_jepa_wrapper(self) -> None:
        from .jepa import GOTJEPAWrapper
        self.jepa_wrapper = GOTJEPAWrapper(
            student_predictor=self.model.per_track_predictor,
            inv_weight=self.config.get('losses', {}).get('jepa_inv_weight', 1.0),
            cov_weight=self.config.get('losses', {}).get('jepa_cov_weight', 0.5),
        ).to(self.device)

        # Corruption bank for the student branch.
        from .augment import SurgicalCorruption
        aug_cfg = self.config.get('augmentation', {})
        self.corruption = SurgicalCorruption(
            smoke_p=aug_cfg.get('smoke_p', 0.4),
            blood_p=aug_cfg.get('blood_p', 0.2),
            spec_p=aug_cfg.get('spec_p', 0.3),
            blur_p=aug_cfg.get('blur_p', 0.3),
            jitter_p=aug_cfg.get('jitter_p', 0.5),
            cutout_p=aug_cfg.get('cutout_p', 0.2),
        ).to(self.device)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt_cfg = self.config.get('optimization', {})
        lr = opt_cfg.get('lr', 1e-4)
        wd = opt_cfg.get('weight_decay', 1e-2)

        params = []
        if self.stage == 'stage2_jepa':
            # Only student + ProjNet + Expander are trainable.
            assert self.jepa_wrapper is not None
            params = [p for p in self.jepa_wrapper.parameters() if p.requires_grad]
        else:
            params = [p for p in self.model.parameters() if p.requires_grad]

        self.logger.info(f"Trainable params: {sum(p.numel() for p in params):,}")
        return AdamW(params, lr=lr, weight_decay=wd)

    def _build_scheduler(self):
        opt_cfg = self.config.get('optimization', {})
        epochs = opt_cfg.get('epochs', 15)
        min_lr = opt_cfg.get('min_lr', 1e-6)
        return CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=min_lr)

    # --- Training step dispatch -------------------------------------- #

    def _step_stage1_or_3_or_4(self, batch: Dict[str, Any]) -> Dict[str, float]:
        current_video = batch['current_video'].to(self.device, non_blocking=True)
        detr_targets = batch['detr_targets']
        per_track_targets = batch['per_track_targets']
        reid_labels = batch['reid_labels']

        out = self.model(
            current_video=current_video,
            per_track_targets=per_track_targets,
            detr_targets=detr_targets,
            reid_labels=reid_labels,
            mode='train',
        )

        loss = out['total_loss']
        if loss is None or loss.requires_grad is False:
            self.logger.warning("Total loss is None or has no grad — skipping step.")
            return {}

        loss.backward()

        clip_norm = self.config.get('optimization', {}).get('gradient_clip_norm', 1.0)
        if clip_norm > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=clip_norm)

        self.optimizer.step()
        self.optimizer.zero_grad()
        self.global_step += 1

        loss_dict = out.get('loss_dict', {})
        loss_dict['total'] = float(loss.item())
        return loss_dict

    def _step_stage2_jepa(self, batch: Dict[str, Any]) -> Dict[str, float]:
        assert self.jepa_wrapper is not None

        current_video = batch['current_video'].to(self.device, non_blocking=True)
        per_track_targets = batch['per_track_targets']

        # Corrupt the current frame — last temporal slice — only for the student.
        clean_video = current_video
        dirty_video = current_video.clone()
        last = dirty_video[:, :, -1]                               # (B, C, H, W)
        dirty_video[:, :, -1] = self.corruption(last)

        # Encode both branches to get token representations.
        reality_clean, _ = self.model.encode_frames(clean_video)
        reality_dirty, _ = self.model.encode_frames(dirty_video)

        clean_tokens = self.model.pred_token_proj(reality_clean)   # (B, T, N, C_pred)
        dirty_tokens = self.model.pred_token_proj(reality_dirty)   # (B, T, N, C_pred)

        N_tokens = clean_tokens.size(2)
        hw = int(N_tokens ** 0.5)
        H_pred = W_pred = hw

        from .predictor import gaussian_label_encoding

        # Gather all tracks across the batch into one pseudo-batch for efficient
        # training of the predictor.
        ref_feats_list = []
        ref_labels_list = []
        clean_cur_list = []
        dirty_cur_list = []
        for b, tracks in enumerate(per_track_targets):
            if not tracks:
                continue
            ref0 = clean_tokens[b, 0]
            ref1 = clean_tokens[b, 1]
            for sample in tracks:
                heat0 = gaussian_label_encoding(
                    sample.ref_bbox_0.to(self.device).view(1, 4), H_pred, W_pred
                ).view(1, -1, 1)
                heat1 = gaussian_label_encoding(
                    sample.ref_bbox_1.to(self.device).view(1, 4), H_pred, W_pred
                ).view(1, -1, 1)
                ref_feats_list.append(torch.cat([ref0.unsqueeze(0), ref1.unsqueeze(0)], dim=1))
                ref_labels_list.append(torch.cat([heat0, heat1], dim=1))
                clean_cur_list.append(clean_tokens[b, -1].unsqueeze(0))
                dirty_cur_list.append(dirty_tokens[b, -1].unsqueeze(0))

        if not ref_feats_list:
            return {}

        ref_feats = torch.cat(ref_feats_list, dim=0)               # (N_tracks, 2N, C_pred)
        ref_labels = torch.cat(ref_labels_list, dim=0)             # (N_tracks, 2N, 1)
        clean_cur = torch.cat(clean_cur_list, dim=0)               # (N_tracks, N, C_pred)
        dirty_cur = torch.cat(dirty_cur_list, dim=0)               # (N_tracks, N, C_pred)

        result = self.jepa_wrapper(
            reference_features=ref_feats,
            label_encoding=ref_labels,
            current_features_clean=clean_cur,
            current_features_dirty=dirty_cur,
        )
        loss = result['loss']
        loss.backward()

        clip_norm = self.config.get('optimization', {}).get('gradient_clip_norm', 1.0)
        if clip_norm > 0:
            nn.utils.clip_grad_norm_(
                [p for p in self.jepa_wrapper.parameters() if p.requires_grad],
                max_norm=clip_norm,
            )

        self.optimizer.step()
        self.optimizer.zero_grad()
        self.global_step += 1

        return result['loss_dict']

    # --- Training loop ----------------------------------------------- #

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        if self.jepa_wrapper is not None:
            self.jepa_wrapper.train()

        meter = MetricLogger()
        assert self.train_loader is not None

        for batch_idx, batch in enumerate(self.train_loader):
            if self.stage == 'stage2_jepa':
                stats = self._step_stage2_jepa(batch)
            else:
                stats = self._step_stage1_or_3_or_4(batch)

            if stats:
                meter.update(**stats)

            log_freq = self.config.get('optimization', {}).get('log_freq', 10)
            if batch_idx % log_freq == 0:
                self.logger.info(
                    f"[{self.stage}] epoch {epoch} | batch {batch_idx}/{len(self.train_loader)} | "
                    f"loss={stats.get('total', stats.get('jepa_total', 0.0)):.4f}"
                )

        self.scheduler.step()
        return meter.avg_dict()

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        if self.val_loader is None:
            return {}

        meter = MetricLogger()
        for batch in self.val_loader:
            if self.stage == 'stage2_jepa':
                # Re-use training step — no gradient, but computes losses.
                pass
            else:
                current_video = batch['current_video'].to(self.device)
                out = self.model(
                    current_video=current_video,
                    per_track_targets=batch['per_track_targets'],
                    detr_targets=batch['detr_targets'],
                    reid_labels=batch['reid_labels'],
                    mode='train',   # re-use train path for loss computation
                )
                if out.get('total_loss') is not None:
                    meter.update(**out.get('loss_dict', {}))
        return meter.avg_dict()

    def train(self, num_epochs: int) -> None:
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            train_stats = self.train_epoch(epoch)
            val_stats = self.validate(epoch) if self.val_loader is not None else {}

            self.logger.info(
                f"Epoch {epoch} | train: {train_stats} | val: {val_stats}"
            )

            # Save latest.
            save_checkpoint(
                {
                    'epoch': epoch,
                    'model': self.model.state_dict(),
                    'jepa': self.jepa_wrapper.state_dict() if self.jepa_wrapper is not None else None,
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict(),
                    'config': self.config,
                    'stage': self.stage,
                },
                path=str(self.output_dir / 'latest.pth.tar'),
            )

            # Checkpoint best-val.
            val_loss = val_stats.get('total', float('inf'))
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                save_checkpoint(
                    {
                        'epoch': epoch,
                        'model': self.model.state_dict(),
                        'jepa': self.jepa_wrapper.state_dict() if self.jepa_wrapper is not None else None,
                        'config': self.config,
                        'stage': self.stage,
                    },
                    path=str(self.output_dir / 'best.pth.tar'),
                    is_best=True,
                )

    def load_checkpoint(self, path: str) -> None:
        ckpt = load_checkpoint(path, map_location=str(self.device))
        self.model.load_state_dict(ckpt['model'], strict=False)
        if ckpt.get('jepa') is not None and self.jepa_wrapper is not None:
            self.jepa_wrapper.load_state_dict(ckpt['jepa'], strict=False)
        if 'optimizer' in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt['optimizer'])
            except Exception as e:  # pragma: no cover
                self.logger.warning(f"Optimizer state not restored: {e}")
        self.current_epoch = ckpt.get('epoch', 0) + 1
        self.logger.info(f"Resumed from {path} at epoch {self.current_epoch}")
