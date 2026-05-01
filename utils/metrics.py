"""
Evaluation metrics for interactive medical image segmentation.

Key metrics:
- IoU (Intersection over Union) / Jaccard index
- Dice coefficient
- NOC@IoU  (Number of Clicks to reach a target IoU)
- HD95  (95th-percentile Hausdorff distance)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import label as nd_label
from scipy.spatial.distance import directed_hausdorff


# ---------------------------------------------------------------------------
# Per-sample metrics
# ---------------------------------------------------------------------------

def compute_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Binary IoU between *pred* and *target*.

    Args:
        pred: predicted binary mask (H, W), values 0 or 1.
        target: ground-truth binary mask (H, W), values 0 or 1.

    Returns:
        IoU in [0, 1].  Returns 0.0 when both masks are empty.
    """
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = (pred & target).sum()
    union = (pred | target).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection) / float(union)


def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Binary Dice / F1 coefficient.

    Args:
        pred: predicted binary mask (H, W).
        target: ground-truth binary mask (H, W).

    Returns:
        Dice score in [0, 1].
    """
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = (pred & target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(2 * intersection) / float(denom)


def compute_hd95(pred: np.ndarray, target: np.ndarray) -> float:
    """
    95th-percentile Hausdorff distance between surface voxels.

    Returns ``float('inf')`` when one or both masks are empty.
    """
    pred_pts = np.argwhere(pred > 0)
    target_pts = np.argwhere(target > 0)

    if len(pred_pts) == 0 or len(target_pts) == 0:
        return float("inf")

    d1 = directed_hausdorff(pred_pts, target_pts)[0]
    d2 = directed_hausdorff(target_pts, pred_pts)[0]
    # Combine forward and backward distances, then take 95th percentile
    fwd = np.array([np.min(np.linalg.norm(target_pts - p, axis=1)) for p in pred_pts])
    bwd = np.array([np.min(np.linalg.norm(pred_pts - p, axis=1)) for p in target_pts])
    all_dists = np.concatenate([fwd, bwd])
    return float(np.percentile(all_dists, 95))


# ---------------------------------------------------------------------------
# Number-of-Clicks (NOC) metric
# ---------------------------------------------------------------------------

def noc_at_iou(
    iou_per_click: List[float],
    target_iou: float = 0.85,
    max_clicks: int = 20,
) -> int:
    """
    Return the number of clicks required to first reach *target_iou*.

    Args:
        iou_per_click: list of IoU values indexed by number of clicks
                       (index 0 = IoU after 1 click, etc.).
        target_iou: IoU threshold to reach.
        max_clicks: cap returned when target is never reached.

    Returns:
        Integer number of clicks, or *max_clicks* if never reached.
    """
    for i, iou in enumerate(iou_per_click, start=1):
        if iou >= target_iou:
            return i
    return max_clicks


# ---------------------------------------------------------------------------
# Aggregate metrics over a dataset
# ---------------------------------------------------------------------------

class SegmentationMetrics:
    """
    Accumulate per-sample segmentation metrics and compute dataset-level
    statistics.

    Usage::

        metrics = SegmentationMetrics()
        for pred, target in predictions:
            metrics.update(pred, target)
        results = metrics.compute()
    """

    def __init__(self) -> None:
        self._iou: List[float] = []
        self._dice: List[float] = []
        self._hd95: List[float] = []

    def reset(self) -> None:
        """Clear accumulated statistics."""
        self._iou.clear()
        self._dice.clear()
        self._hd95.clear()

    def update(self, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """
        Compute metrics for one sample and add them to the running totals.

        Args:
            pred: predicted binary mask (H, W).
            target: ground-truth binary mask (H, W).

        Returns:
            Dict with ``iou``, ``dice``, and ``hd95`` for this sample.
        """
        iou = compute_iou(pred, target)
        dice = compute_dice(pred, target)
        hd95 = compute_hd95(pred, target)
        self._iou.append(iou)
        self._dice.append(dice)
        if not np.isinf(hd95):
            self._hd95.append(hd95)
        return {"iou": iou, "dice": dice, "hd95": hd95}

    def compute(self) -> Dict[str, float]:
        """Return mean metrics over all accumulated samples."""
        results: Dict[str, float] = {}
        if self._iou:
            results["mean_iou"] = float(np.mean(self._iou))
            results["std_iou"] = float(np.std(self._iou))
        if self._dice:
            results["mean_dice"] = float(np.mean(self._dice))
            results["std_dice"] = float(np.std(self._dice))
        if self._hd95:
            results["mean_hd95"] = float(np.mean(self._hd95))
            results["std_hd95"] = float(np.std(self._hd95))
        return results


class InteractiveMetrics:
    """
    Track NOC@IoU metrics for interactive segmentation.

    For each image the caller provides an ordered list of IoU values
    (one per click round). This class computes the mean NOC required to
    reach several IoU thresholds.
    """

    NOC_IOU_THRESHOLDS = [0.75, 0.80, 0.85, 0.90]

    def __init__(self, max_clicks: int = 20) -> None:
        self.max_clicks = max_clicks
        self._noc_per_threshold: Dict[float, List[int]] = {
            t: [] for t in self.NOC_IOU_THRESHOLDS
        }

    def reset(self) -> None:
        for t in self.NOC_IOU_THRESHOLDS:
            self._noc_per_threshold[t].clear()

    def update(self, iou_per_click: List[float]) -> Dict[str, int]:
        """
        Record NOC values for one sample.

        Args:
            iou_per_click: list of IoU values indexed by click index.

        Returns:
            Dict mapping ``"noc@{threshold}"`` → clicks needed.
        """
        result = {}
        for t in self.NOC_IOU_THRESHOLDS:
            noc = noc_at_iou(iou_per_click, target_iou=t, max_clicks=self.max_clicks)
            self._noc_per_threshold[t].append(noc)
            result[f"noc@{t:.2f}"] = noc
        return result

    def compute(self) -> Dict[str, float]:
        """Return mean NOC for every tracked IoU threshold."""
        return {
            f"mean_noc@{t:.2f}": float(np.mean(v))
            for t, v in self._noc_per_threshold.items()
            if v
        }
