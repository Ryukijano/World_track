"""
OccuSolver — occlusion-aware visibility gating (GOT-JEPA §III-C).

Paper: GOT-JEPA (TCSVT 2026) — https://arxiv.org/abs/2602.14771

OccuSolver refines a frozen Point Tracker (CoTracker) with object
priors so it becomes *object-aware*, and uses the resulting per-point
visibility to gate the current-frame feature map before localisation.

Pipeline:
  1. Point tracker (CoTracker, frozen) returns per-point appearance
     features Q ∈ R^F and 2D coordinates PT ∈ R^2.
  2. PriorEncoder takes the per-track reference labels (Gaussian
     heatmaps) and emits feature-shaped embeddings (p_a, p_b) added
     element-wise to Q at the first and middle frames.
  3. A small 4-head 2-layer ``light-Trans`` transformer refines Q,
     fine-tuned via LadderSide (trainable).
  4. ScaleNet + VisHead predict per-point visibility.
  5. Per-track Gaussian kernel maps the points back to a (H, W)
     visibility map which gates the current-frame features before the
     localiser.

This implementation provides the structural wiring and stub heads.
The actual CoTracker is loaded via ``torch.hub`` when available;
otherwise the caller can enable ``stub=True`` for unit testing.

Stage 4 wiring plan: ``SurgicalMOTSystem`` receives a visibility score
per active track and passes it to ``TrackManager.step`` — which in
turn gates the per-track filter update and Hungarian cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------- #
# 1. CoTracker wrapper                                                    #
# ---------------------------------------------------------------------- #


class CoTrackerWrapper(nn.Module):
    """
    Thin wrapper around the CoTracker point tracker.

    Two init paths:
      * ``hub_name``: loads from ``torch.hub.load('facebookresearch/co-tracker', ...)``.
      * ``stub=True``: uses a lightweight ConvNet feature extractor
        to produce dummy per-point features for unit testing.
    """

    def __init__(
        self,
        hub_name: Optional[str] = 'facebookresearch/co-tracker',
        model_variant: str = 'cotracker3_online',
        feature_dim: int = 128,
        stub: bool = False,
        freeze: bool = True,
    ):
        super().__init__()
        self.stub = stub
        self.feature_dim = feature_dim

        if stub:
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, feature_dim, 3, stride=2, padding=1),
            )
        else:  # pragma: no cover — environment-specific.
            try:
                self.backbone = torch.hub.load(
                    hub_name, model_variant, pretrained=True, trust_repo=True
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load CoTracker from torch.hub ({hub_name}, {model_variant}). "
                    "Pass stub=True for unit tests. "
                    f"Original error: {e}"
                ) from e

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

    def forward(
        self,
        video: torch.Tensor,
        query_points: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            video: (B, T, 3, H, W) clip.
            query_points: optional (B, N, 2) initial query points in
                          normalised [0, 1] coordinates.

        Returns:
            ``{'appearance': (B, N, F), 'coords': (B, T, N, 2),
              'visibility': (B, T, N)}``
        """
        if self.stub:
            B, T, C, H, W = video.shape
            # For the stub we just grab patch features at the query positions.
            if query_points is None:
                N = 128
                query_points = torch.rand(B, N, 2, device=video.device)
            else:
                N = query_points.size(1)

            # Feature map for the first frame only (cheap).
            feat = self.backbone(video[:, 0])                       # (B, F, H', W')
            H_f, W_f = feat.shape[-2:]
            xs = (query_points[..., 0] * (W_f - 1)).long().clamp(0, W_f - 1)
            ys = (query_points[..., 1] * (H_f - 1)).long().clamp(0, H_f - 1)
            appearance = feat[
                torch.arange(B, device=video.device).view(B, 1).expand(B, N),
                :,
                ys,
                xs,
            ]                                                        # (B, N, F)
            coords = query_points.unsqueeze(1).expand(B, T, N, 2)
            visibility = torch.ones(B, T, N, device=video.device)
            return {
                'appearance': appearance,
                'coords': coords,
                'visibility': visibility,
            }

        # Real CoTracker API varies by version — callers must adapt.
        return self.backbone(video, query_points=query_points)


# ---------------------------------------------------------------------- #
# 2. Prior encoder                                                        #
# ---------------------------------------------------------------------- #


class PriorEncoder(nn.Module):
    """
    ToMP-style label encoder — turns the per-track reference Gaussian
    heatmap into a feature embedding that can be element-wise added to
    the point-tracker's per-point appearance features.
    """

    def __init__(self, feature_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, feature_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, feature_dim),
        )

    def forward(
        self,
        heatmap: torch.Tensor,
        query_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            heatmap: (B, 1, H, W) Gaussian heatmap from the reference frame.
            query_points: (B, N, 2) in normalised [0, 1] coords.

        Returns:
            (B, N, feature_dim) embeddings sampled at the query locations.
        """
        feat = self.net(heatmap)                                  # (B, C, H, W)
        B, _, H, W = feat.shape
        N = query_points.size(1)
        xs = (query_points[..., 0] * (W - 1)).long().clamp(0, W - 1)
        ys = (query_points[..., 1] * (H - 1)).long().clamp(0, H - 1)
        embs = feat[
            torch.arange(B, device=heatmap.device).view(B, 1).expand(B, N),
            :,
            ys,
            xs,
        ]
        return embs


# ---------------------------------------------------------------------- #
# 3. Vis / scale heads                                                    #
# ---------------------------------------------------------------------- #


class VisHead(nn.Module):
    """Predict per-point visibility in [0, 1]."""

    def __init__(self, feature_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """(B, N, F) → (B, N, 1)."""
        return self.net(features)


class ScaleNet(nn.Module):
    """
    MLP-Mixer-style conditioner that blends the iterative refined
    features with a global context representation. Lightweight.
    """

    def __init__(self, feature_dim: int = 128):
        super().__init__()
        self.token_mix = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.channel_mix = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """(B, N, F) → (B, N, F)."""
        mixed = self.token_mix(features.mean(dim=1, keepdim=True))
        return self.channel_mix(features + mixed)


# ---------------------------------------------------------------------- #
# 4. Main OccuSolver                                                      #
# ---------------------------------------------------------------------- #


class OccuSolver(nn.Module):
    """
    Top-level OccuSolver module.

    Given a video clip and per-track object priors, produces a per-track
    visibility score in [0, 1] that is used by ``TrackManager`` to gate
    filter updates under occlusion.
    """

    def __init__(
        self,
        feature_dim: int = 128,
        cotracker_kwargs: Optional[Dict] = None,
    ):
        super().__init__()
        cotracker_kwargs = cotracker_kwargs or {'stub': True}
        self.point_tracker = CoTrackerWrapper(
            feature_dim=feature_dim, **cotracker_kwargs
        )
        self.prior_encoder = PriorEncoder(feature_dim=feature_dim)
        # Light-Trans: 4-head 2-layer transformer for Ladder-Side fine-tuning.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=4,
            dim_feedforward=feature_dim * 2,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.light_trans = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.scale_net = ScaleNet(feature_dim=feature_dim)
        self.vis_head = VisHead(feature_dim=feature_dim)

    def forward(
        self,
        video: torch.Tensor,
        ref_heatmap: torch.Tensor,
        query_points: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            video: (B, T, 3, H, W).
            ref_heatmap: (B, 1, H, W) Gaussian prior for one track.
            query_points: (B, N, 2) initial query points in [0, 1].

        Returns:
            ``{'visibility': (B, N), 'coords': (B, T, N, 2),
              'per_track_vis': (B,)}``
        """
        pt_out = self.point_tracker(video, query_points=query_points)
        app = pt_out['appearance']                                 # (B, N, F)
        prior = self.prior_encoder(ref_heatmap, query_points)      # (B, N, F)
        refined = self.light_trans(app + prior)                    # (B, N, F)
        refined = self.scale_net(refined)
        per_point_vis = self.vis_head(refined).squeeze(-1)         # (B, N)
        per_track_vis = per_point_vis.mean(dim=-1)                 # (B,)
        return {
            'visibility': per_point_vis,
            'coords': pt_out['coords'],
            'per_track_vis': per_track_vis,
        }
