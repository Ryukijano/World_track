"""
Data adapter — CholecTrack20 clip samples for the MOT pipeline.

The existing ``core_app.data.video_dataset.CholecDataset`` returns a
single clip with DETR targets at the middle frame. For the per-track
localisation loss we additionally need, for each annotated track in the
clip, a tuple ``(ref_bbox_0, ref_bbox_1, cur_bbox, cls, track_id)``
where all three frames have the track visible.

``MOTCholecDataset`` subclasses ``CholecDataset`` and builds these
per-track tuples alongside the detection / ReID targets. It uses the
``intraoperative_track_id`` key already parsed by the base class.

Clip layout (T frames):
  * frame 0                 → reference frame 0
  * frame 1                 → reference frame 1
  * frame T-1 (last)        → current frame (target of L_track)

For training we sample shorter clips (T=3 or T=4) to keep the per-track
predictor batch size manageable. For inference the stateful tracker
doesn't need ``per_track_targets`` — it uses the active-track state
internally.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..data.video_dataset import CholecDataset
from .system import PerTrackSample


def _annot_to_tracks(
    annotations: List[Dict[str, Any]], img_size: int
) -> Dict[int, Dict[str, Any]]:
    """
    Parse a frame's annotation list into a ``{track_id: info}`` dict.

    Returns only tracks that have both ``intraoperative_track_id`` and
    a valid bounding box. Boxes are converted to normalised cxcywh.
    """
    out: Dict[int, Dict[str, Any]] = {}
    for tool in annotations:
        tid = tool.get('intraoperative_track_id')
        bbox = tool.get('tool_bbox') or tool.get('bbox')
        label = tool.get('instrument') or tool.get('tool_id')
        if tid is None or bbox is None or label is None:
            continue
        x, y, w, h = bbox
        cx = (x + w / 2) / img_size
        cy = (y + h / 2) / img_size
        nw = w / img_size
        nh = h / img_size
        if nw <= 0 or nh <= 0:
            continue
        out[int(tid)] = {
            'bbox': torch.tensor([cx, cy, nw, nh], dtype=torch.float32),
            'cls': int(label) - 1,  # CholecTrack20 uses 1..7; shift to 0..6
        }
    return out


class MOTCholecDataset(CholecDataset):
    """
    CholecTrack20 dataset that emits per-track reference/current tuples.

    The clip length ``clip_length`` controls the number of frames
    sampled. Frames 0 and 1 are used as references; the last frame is
    the current frame. ``per_track_targets`` contains only tracks that
    are visible in ALL three frames (ensures well-defined L_track).
    """

    def __init__(
        self,
        data_root,
        split: str = 'train',
        clip_length: int = 3,
        img_size: int = 336,
        training: bool = True,
    ):
        super().__init__(
            data_root=data_root,
            split=split,
            clip_length=clip_length,
            img_size=img_size,
            training=training,
            prediction_horizons=[1],
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        video, start_idx, frame_numbers = self.clips[idx]

        current_video = self._load_frames(video, start_idx, self.clip_length)

        # Frame numbers for ref_0, ref_1, current.
        if len(frame_numbers) < 3:
            # Pad by repeating — rare edge case.
            frame_numbers = list(frame_numbers) + [frame_numbers[-1]] * (3 - len(frame_numbers))
        ref0_fn = frame_numbers[0]
        ref1_fn = frame_numbers[1]
        cur_fn = frame_numbers[-1]

        # Parse annotations per frame → track-id-indexed dicts.
        ref0_tracks = _annot_to_tracks(
            self.annotations.get(video, {}).get(str(ref0_fn), []), self.img_size
        )
        ref1_tracks = _annot_to_tracks(
            self.annotations.get(video, {}).get(str(ref1_fn), []), self.img_size
        )
        cur_tracks = _annot_to_tracks(
            self.annotations.get(video, {}).get(str(cur_fn), []), self.img_size
        )

        # DETR targets at the current (last) frame.
        cur_labels, cur_boxes = [], []
        for info in cur_tracks.values():
            cur_labels.append(info['cls'])
            cur_boxes.append(info['bbox'])

        # Per-track targets — tracks visible in all three frames.
        per_track_samples: List[PerTrackSample] = []
        track_ids_for_reid: List[int] = []
        cls_for_reid: List[int] = []
        shared_ids = (
            set(ref0_tracks.keys()) & set(ref1_tracks.keys()) & set(cur_tracks.keys())
        )
        for tid in sorted(shared_ids):
            per_track_samples.append(
                PerTrackSample(
                    batch_idx=0,  # filled in by collate_fn
                    ref_bbox_0=ref0_tracks[tid]['bbox'],
                    ref_bbox_1=ref1_tracks[tid]['bbox'],
                    cur_bbox=cur_tracks[tid]['bbox'],
                    cls=cur_tracks[tid]['cls'],
                    track_id=tid,
                )
            )
            track_ids_for_reid.append(tid)
            cls_for_reid.append(cur_tracks[tid]['cls'])

        return {
            'current_video': current_video,
            'detr_targets': {
                'labels': torch.tensor(cur_labels, dtype=torch.long)
                if cur_labels
                else torch.zeros(0, dtype=torch.long),
                'boxes': torch.stack(cur_boxes)
                if cur_boxes
                else torch.zeros(0, 4, dtype=torch.float32),
            },
            'per_track_samples': per_track_samples,
            'reid_track_ids': torch.tensor(track_ids_for_reid, dtype=torch.long)
            if track_ids_for_reid
            else torch.zeros(0, dtype=torch.long),
            'reid_classes': torch.tensor(cls_for_reid, dtype=torch.long)
            if cls_for_reid
            else torch.zeros(0, dtype=torch.long),
            'video_name': video,
            'frame_idx': start_idx,
            'frame_numbers': frame_numbers,
        }


def mot_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for ``MOTCholecDataset``.

    * ``current_video`` — stacked into (B, C, T, H, W).
    * ``detr_targets`` — kept as list-of-dicts (existing convention).
    * ``per_track_targets`` — list of length B; each is a list of
      ``PerTrackSample``. The ``batch_idx`` field is filled in here.
    * ``reid_labels`` — list of B tensors of track ids.
    """
    current_videos = torch.stack([b['current_video'] for b in batch])

    detr_targets = [b['detr_targets'] for b in batch]

    per_track_targets: List[List[PerTrackSample]] = []
    for b_idx, b in enumerate(batch):
        samples = []
        for s in b['per_track_samples']:
            # Re-emit PerTrackSample with correct batch_idx.
            samples.append(
                PerTrackSample(
                    batch_idx=b_idx,
                    ref_bbox_0=s.ref_bbox_0,
                    ref_bbox_1=s.ref_bbox_1,
                    cur_bbox=s.cur_bbox,
                    cls=s.cls,
                    track_id=s.track_id,
                )
            )
        per_track_targets.append(samples)

    reid_labels = [b['reid_track_ids'] for b in batch]

    return {
        'current_video': current_videos,
        'detr_targets': detr_targets,
        'per_track_targets': per_track_targets,
        'reid_labels': reid_labels,
        'video_names': [b['video_name'] for b in batch],
        'frame_indices': [b['frame_idx'] for b in batch],
    }
