"""
Entry point for training the Surgical MOT system.

Usage:

    python -m core_app.mot.main \
        --fname configs/train_mot/dinov2/cholec20-mot-stage1-supervised.yaml \
        --devices cuda:0 \
        --debugmode False

The config's ``meta.stage`` key chooses the stage (``stage1_supervised``,
``stage2_jepa``, ``stage3_joint``, or ``stage4_full``).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core_app.mot.data import MOTCholecDataset, mot_collate_fn
from core_app.mot.trainer import MOTTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='Train Surgical MOT system (GOT-stack)')
    parser.add_argument('--fname', type=str, required=True, help='Path to config YAML.')
    parser.add_argument('--devices', nargs='+', default=['cuda:0'], help='GPU devices (first used).')
    parser.add_argument('--debugmode', type=lambda s: s.lower() == 'true', default=False,
                        help='Reduce dataset size for quick smoke tests.')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from.')
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def build_dataloaders(config: dict, debug: bool = False):
    data_cfg = config.get('data', {})
    clip_length = data_cfg.get('clip_length', 3)
    img_size = data_cfg.get('img_size', 392)
    roots = data_cfg.get('datasets', [])
    assert roots, "config.data.datasets must contain at least one root path."

    train_ds = MOTCholecDataset(
        data_root=roots[0],
        split='train',
        clip_length=clip_length,
        img_size=img_size,
        training=True,
    )
    val_ds = MOTCholecDataset(
        data_root=roots[0],
        split='val',
        clip_length=clip_length,
        img_size=img_size,
        training=False,
    )

    if debug:
        train_ds.clips = train_ds.clips[:32]
        val_ds.clips = val_ds.clips[:16]
        print(f"[debug] {len(train_ds.clips)} train / {len(val_ds.clips)} val clips")

    batch_size = data_cfg.get('batch_size', 2)
    num_workers = data_cfg.get('num_workers', 4)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=data_cfg.get('pin_memory', True),
        collate_fn=mot_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=data_cfg.get('pin_memory', True),
        collate_fn=mot_collate_fn,
        drop_last=False,
    )
    return train_loader, val_loader


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )

    args = parse_args()
    config = load_config(args.fname)
    device = args.devices[0]

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    print(f"Loading config: {args.fname}")
    print(f"Stage: {config.get('meta', {}).get('stage', 'stage1_supervised')}")
    print(f"Device: {device}")

    train_loader, val_loader = build_dataloaders(config, debug=args.debugmode)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    trainer = MOTTrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    if args.resume:
        print(f"Resuming from {args.resume}")
        trainer.load_checkpoint(args.resume)

    num_epochs = config.get('optimization', {}).get('epochs', 15)
    trainer.train(num_epochs=num_epochs)
    print("Training complete.")


if __name__ == '__main__':
    main()
