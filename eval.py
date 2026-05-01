"""
Evaluation script for Interactive Medical Image Segmentation baseline.

Simulates interactive clicks iteratively and computes NOC@IoU, mean IoU,
mean Dice, and mean HD95 metrics over a test set.

Usage::

    python eval.py \\
        --config configs/default.yaml \\
        --test_index data/test.json \\
        --checkpoint checkpoints/run/best_model.pt \\
        --output_dir results/run1
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.dataset import (
    MedicalSegmentationDataset,
    simulate_clicks,
    clicks_to_heatmap,
)
from models.interactive_unet import InteractiveUNet
from utils.metrics import SegmentationMetrics, InteractiveMetrics, compute_iou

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


def load_model(checkpoint_path: str, cfg: dict, device: torch.device) -> InteractiveUNet:
    model_cfg = cfg["model"]
    model = InteractiveUNet(
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        base_filters=model_cfg["base_filters"],
        depth=model_cfg["depth"],
        use_attention=model_cfg["use_attention"],
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("Loaded checkpoint from epoch %d", ckpt.get("epoch", -1))
    return model


def _simulate_interactive_round(
    model: InteractiveUNet,
    image: np.ndarray,
    target_mask: np.ndarray,
    current_pred: np.ndarray,
    pos_clicks: list,
    neg_clicks: list,
    device: torch.device,
    image_size: tuple,
) -> np.ndarray:
    """
    Run one interactive round: add a corrective click on the worst-predicted
    region and obtain a new prediction.

    Args:
        model: the segmentation model (eval mode).
        image: normalised grayscale image (H, W).
        target_mask: ground-truth binary mask (H, W).
        current_pred: current predicted binary mask (H, W).
        pos_clicks: existing positive click list.
        neg_clicks: existing negative click list.
        device: torch device.
        image_size: (H, W) used when building heatmaps.

    Returns:
        New predicted binary mask (H, W).
    """
    h, w = image_size

    # Determine error regions and add a corrective click
    false_neg = (target_mask > 0) & (current_pred == 0)
    false_pos = (current_pred > 0) & (target_mask == 0)

    if false_neg.sum() >= false_pos.sum():
        # Add a positive click in the false-negative region
        coords = np.argwhere(false_neg)
        if len(coords) > 0:
            idx = np.random.randint(len(coords))
            pos_clicks.append((int(coords[idx, 0]), int(coords[idx, 1])))
    else:
        # Add a negative click in the false-positive region
        coords = np.argwhere(false_pos)
        if len(coords) > 0:
            idx = np.random.randint(len(coords))
            neg_clicks.append((int(coords[idx, 0]), int(coords[idx, 1])))

    pos_map = clicks_to_heatmap(pos_clicks, h, w)
    neg_map = clicks_to_heatmap(neg_clicks, h, w)
    input_arr = np.stack([image, pos_map, neg_map], axis=0)
    input_tensor = torch.from_numpy(input_arr).unsqueeze(0).float().to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()
    return pred


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: InteractiveUNet,
    dataset: MedicalSegmentationDataset,
    cfg: dict,
    device: torch.device,
    output_dir: str,
) -> dict:
    eval_cfg = cfg["evaluation"]
    max_clicks = eval_cfg["max_clicks"]
    interactive_rounds = eval_cfg["interactive_rounds"]
    image_size = tuple(cfg["data"]["image_size"])

    seg_metrics = SegmentationMetrics()
    interactive_metrics = InteractiveMetrics(max_clicks=max_clicks)

    os.makedirs(output_dir, exist_ok=True)
    per_sample_results = []

    for idx in range(len(dataset)):
        sample = dataset[idx]
        image_tensor = sample["image"]          # (3, H, W)
        target_mask = sample["mask"].numpy()    # (H, W)
        meta = sample["meta"]

        image_np = image_tensor[0].numpy()      # grayscale
        pos_clicks = list(meta["pos_clicks"])
        neg_clicks = list(meta["neg_clicks"])

        # Initial prediction
        input_tensor = image_tensor.unsqueeze(0).float().to(device)
        logits = model(input_tensor)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()

        iou_per_click = [compute_iou(pred, target_mask)]

        # Iterative refinement
        for _ in range(interactive_rounds - 1):
            pred = _simulate_interactive_round(
                model, image_np, target_mask, pred,
                pos_clicks, neg_clicks, device, image_size,
            )
            iou_per_click.append(compute_iou(pred, target_mask))

        # Compute final-round metrics
        seg_sample = seg_metrics.update(pred, target_mask)
        noc_sample = interactive_metrics.update(iou_per_click)

        per_sample_results.append(
            {
                "source": meta["source"],
                "slice_index": meta["slice_index"],
                "iou_trajectory": iou_per_click,
                **seg_sample,
                **noc_sample,
            }
        )

        if (idx + 1) % 50 == 0:
            logger.info(
                "  Evaluated %d/%d samples — running mean IoU: %.4f",
                idx + 1, len(dataset),
                float(np.mean([r["iou"] for r in per_sample_results])),
            )

    # Aggregate
    global_results = {
        **seg_metrics.compute(),
        **interactive_metrics.compute(),
    }

    # Save detailed per-sample results
    details_path = os.path.join(output_dir, "per_sample_results.json")
    with open(details_path, "w") as f:
        json.dump(per_sample_results, f, indent=2)

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(global_results, f, indent=2)

    return global_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate interactive medical image segmentation model"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--test_index", required=True, help="JSON index for test set")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint .pt")
    parser.add_argument("--output_dir", default="results/eval")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)
    logger.info("Using device: %s", device)

    model = load_model(args.checkpoint, cfg, device)

    data_cfg = cfg["data"]
    test_ds = MedicalSegmentationDataset(
        index_file=args.test_index,
        image_size=tuple(data_cfg["image_size"]),
        num_positive_clicks=data_cfg["num_positive_clicks"],
        num_negative_clicks=data_cfg["num_negative_clicks"],
        slice_axis=data_cfg["slice_axis"],
        augment=False,
        split="test",
    )
    logger.info("Test samples: %d", len(test_ds))

    results = evaluate(model, test_ds, cfg, device, args.output_dir)

    logger.info("=== Evaluation Results ===")
    for k, v in sorted(results.items()):
        logger.info("  %-30s %.4f", k, v)


if __name__ == "__main__":
    main()
