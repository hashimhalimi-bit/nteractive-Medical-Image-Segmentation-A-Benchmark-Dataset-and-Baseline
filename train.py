"""
Training script for Interactive Medical Image Segmentation baseline.

Usage::

    python train.py \\
        --config configs/default.yaml \\
        --train_index data/train.json \\
        --val_index   data/val.json   \\
        --output_dir  checkpoints/run1

The training index files are JSON lists; see ``data/dataset.py`` for the
expected format.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from data.dataset import MedicalSegmentationDataset
from models.interactive_unet import InteractiveUNet, CombinedLoss
from utils.metrics import SegmentationMetrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg: dict, device: torch.device) -> InteractiveUNet:
    model_cfg = cfg["model"]
    model = InteractiveUNet(
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        base_filters=model_cfg["base_filters"],
        depth=model_cfg["depth"],
        use_attention=model_cfg["use_attention"],
    )
    return model.to(device)


def build_optimizer(model: nn.Module, cfg: dict):
    train_cfg = cfg["training"]
    return AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )


def build_scheduler(optimizer, cfg: dict, num_epochs: int):
    sched_name = cfg["training"].get("lr_scheduler", "cosine")
    if sched_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=num_epochs)
    if sched_name == "step":
        return StepLR(optimizer, step_size=num_epochs // 3, gamma=0.1)
    if sched_name == "plateau":
        return ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    raise ValueError(f"Unknown lr_scheduler: {sched_name}")


def save_checkpoint(
    model: nn.Module,
    optimizer,
    epoch: int,
    val_metrics: dict,
    save_dir: str,
    is_best: bool = False,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_metrics": val_metrics,
    }
    path = os.path.join(save_dir, f"checkpoint_epoch{epoch:04d}.pt")
    torch.save(state, path)
    if is_best:
        best_path = os.path.join(save_dir, "best_model.pt")
        torch.save(state, best_path)
        logger.info("  → saved best model to %s", best_path)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
    grad_clip: float,
    epoch: int,
    writer: SummaryWriter,
) -> float:
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(loader):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        global_step = epoch * len(loader) + step
        writer.add_scalar("train/step_loss", loss.item(), global_step)

    mean_loss = total_loss / max(len(loader), 1)
    writer.add_scalar("train/epoch_loss", mean_loss, epoch)
    return mean_loss


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> dict:
    model.eval()
    metrics = SegmentationMetrics()
    total_loss = 0.0

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()

        preds = logits.argmax(dim=1).cpu().numpy()
        targets = masks.cpu().numpy()
        for pred, target in zip(preds, targets):
            metrics.update(pred, target)

    val_metrics = metrics.compute()
    val_metrics["loss"] = total_loss / max(len(loader), 1)

    for k, v in val_metrics.items():
        writer.add_scalar(f"val/{k}", v, epoch)

    return val_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train interactive medical image segmentation model"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--train_index", required=True, help="JSON index for training set")
    parser.add_argument("--val_index", required=True, help="JSON index for validation set")
    parser.add_argument("--output_dir", default="checkpoints/run")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)
    logger.info("Using device: %s", device)

    # Datasets
    data_cfg = cfg["data"]
    train_ds = MedicalSegmentationDataset(
        index_file=args.train_index,
        image_size=tuple(data_cfg["image_size"]),
        num_positive_clicks=data_cfg["num_positive_clicks"],
        num_negative_clicks=data_cfg["num_negative_clicks"],
        slice_axis=data_cfg["slice_axis"],
        augment=data_cfg["augment"],
        split="train",
    )
    val_ds = MedicalSegmentationDataset(
        index_file=args.val_index,
        image_size=tuple(data_cfg["image_size"]),
        num_positive_clicks=data_cfg["num_positive_clicks"],
        num_negative_clicks=data_cfg["num_negative_clicks"],
        slice_axis=data_cfg["slice_axis"],
        augment=False,
        split="val",
    )
    logger.info("Train samples: %d  |  Val samples: %d", len(train_ds), len(val_ds))

    train_cfg = cfg["training"]
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        pin_memory=True,
    )

    # Model, loss, optimiser
    model = build_model(cfg, device)
    criterion = CombinedLoss(
        ce_weight=train_cfg["loss"]["ce_weight"],
        dice_weight=train_cfg["loss"]["dice_weight"],
    ).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, train_cfg["epochs"])

    log_dir = os.path.join(args.output_dir, "logs")
    writer = SummaryWriter(log_dir=log_dir)

    best_iou = 0.0
    val_interval = train_cfg.get("val_interval", 1)

    for epoch in range(1, train_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            train_cfg["grad_clip"], epoch, writer,
        )

        if epoch % val_interval == 0:
            val_metrics = validate(model, val_loader, criterion, device, epoch, writer)
            mean_iou = val_metrics.get("mean_iou", 0.0)
            is_best = mean_iou > best_iou
            if is_best:
                best_iou = mean_iou
            save_checkpoint(model, optimizer, epoch, val_metrics, args.output_dir, is_best)
            logger.info(
                "Epoch %d/%d  train_loss=%.4f  val_loss=%.4f  mean_iou=%.4f  "
                "mean_dice=%.4f  time=%.1fs",
                epoch, train_cfg["epochs"],
                train_loss, val_metrics["loss"],
                val_metrics.get("mean_iou", 0.0),
                val_metrics.get("mean_dice", 0.0),
                time.time() - t0,
            )
        else:
            logger.info(
                "Epoch %d/%d  train_loss=%.4f  time=%.1fs",
                epoch, train_cfg["epochs"], train_loss, time.time() - t0,
            )

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_metrics.get("mean_iou", 0.0) if epoch % val_interval == 0 else train_loss)
        else:
            scheduler.step()

    writer.close()
    logger.info("Training complete. Best val IoU: %.4f", best_iou)


if __name__ == "__main__":
    main()
