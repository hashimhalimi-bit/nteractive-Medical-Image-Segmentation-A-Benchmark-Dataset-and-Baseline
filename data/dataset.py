"""
Dataset utilities for Interactive Medical Image Segmentation Benchmark.

Supports loading 2D slices from volumetric medical images (NIfTI, DICOM)
and simulates user interaction clicks for training and evaluation.
"""

import os
import json
import random
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import torch
from torch.utils.data import Dataset
import SimpleITK as sitk
import cv2


def load_nifti_volume(path: str) -> Tuple[np.ndarray, Any]:
    """Load a NIfTI volume and return numpy array and metadata."""
    image = sitk.ReadImage(path)
    array = sitk.GetArrayFromImage(image)  # (D, H, W)
    spacing = image.GetSpacing()
    return array, spacing


def normalize_intensity(
    image: np.ndarray,
    window_center: Optional[float] = None,
    window_width: Optional[float] = None,
) -> np.ndarray:
    """
    Normalize image intensity to [0, 1].

    If window_center and window_width are provided, applies windowing
    (common for CT images). Otherwise uses min-max normalization.
    """
    if window_center is not None and window_width is not None:
        lower = window_center - window_width / 2.0
        upper = window_center + window_width / 2.0
        image = np.clip(image, lower, upper)

    min_val = image.min()
    max_val = image.max()
    if max_val > min_val:
        image = (image - min_val) / (max_val - min_val)
    else:
        image = np.zeros_like(image, dtype=np.float32)
    return image.astype(np.float32)


def extract_2d_slices(
    volume: np.ndarray,
    mask: np.ndarray,
    axis: int = 0,
    min_foreground_ratio: float = 0.001,
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """
    Extract 2D slices along a given axis that contain sufficient foreground.

    Args:
        volume: (D, H, W) image volume.
        mask: (D, H, W) segmentation mask volume.
        axis: axis along which to slice (0=axial, 1=coronal, 2=sagittal).
        min_foreground_ratio: minimum fraction of foreground pixels per slice.

    Returns:
        List of (image_slice, mask_slice, slice_index) tuples.
    """
    slices = []
    n = volume.shape[axis]
    for i in range(n):
        if axis == 0:
            img_slice = volume[i]
            msk_slice = mask[i]
        elif axis == 1:
            img_slice = volume[:, i, :]
            msk_slice = mask[:, i, :]
        else:
            img_slice = volume[:, :, i]
            msk_slice = mask[:, :, i]

        fg_ratio = (msk_slice > 0).sum() / msk_slice.size
        if fg_ratio >= min_foreground_ratio:
            slices.append((img_slice, msk_slice, i))
    return slices


def simulate_clicks(
    mask: np.ndarray,
    num_positive: int = 1,
    num_negative: int = 1,
    border_margin: int = 5,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Simulate user interaction clicks on a segmentation mask.

    Positive clicks are sampled from the foreground (eroded to avoid borders).
    Negative clicks are sampled from the background region near the object.

    Args:
        mask: 2D binary mask (H, W).
        num_positive: number of positive click points to sample.
        num_negative: number of negative click points to sample.
        border_margin: erosion margin in pixels to avoid boundary clicks.

    Returns:
        Tuple of (positive_clicks, negative_clicks), each a list of (row, col).
    """
    pos_clicks = []
    neg_clicks = []

    fg = (mask > 0).astype(np.uint8)
    bg = (mask == 0).astype(np.uint8)

    # Erode foreground to keep clicks away from boundary
    kernel = np.ones((border_margin * 2 + 1, border_margin * 2 + 1), np.uint8)
    eroded_fg = cv2.erode(fg, kernel, iterations=1)

    fg_coords = np.argwhere(eroded_fg > 0)
    if len(fg_coords) >= num_positive:
        indices = np.random.choice(len(fg_coords), num_positive, replace=False)
        pos_clicks = [(int(r), int(c)) for r, c in fg_coords[indices]]
    elif len(fg_coords) > 0:
        indices = np.random.choice(len(fg_coords), num_positive, replace=True)
        pos_clicks = [(int(r), int(c)) for r, c in fg_coords[indices]]

    # Dilate foreground and subtract to get near-boundary background
    dilated_fg = cv2.dilate(fg, kernel, iterations=3)
    near_bg = dilated_fg * bg
    bg_coords = np.argwhere(near_bg > 0)
    if len(bg_coords) == 0:
        bg_coords = np.argwhere(bg > 0)

    if len(bg_coords) >= num_negative:
        indices = np.random.choice(len(bg_coords), num_negative, replace=False)
        neg_clicks = [(int(r), int(c)) for r, c in bg_coords[indices]]
    elif len(bg_coords) > 0:
        indices = np.random.choice(len(bg_coords), num_negative, replace=True)
        neg_clicks = [(int(r), int(c)) for r, c in bg_coords[indices]]

    return pos_clicks, neg_clicks


def clicks_to_heatmap(
    clicks: List[Tuple[int, int]],
    height: int,
    width: int,
    sigma: float = 5.0,
) -> np.ndarray:
    """
    Convert a list of click coordinates to a Gaussian heatmap.

    Args:
        clicks: list of (row, col) click positions.
        height: output map height.
        width: output map width.
        sigma: standard deviation of the Gaussian kernel.

    Returns:
        Heatmap of shape (H, W) with values in [0, 1].
    """
    heatmap = np.zeros((height, width), dtype=np.float32)
    for r, c in clicks:
        y_grid, x_grid = np.ogrid[:height, :width]
        gauss = np.exp(-((y_grid - r) ** 2 + (x_grid - c) ** 2) / (2 * sigma ** 2))
        heatmap = np.maximum(heatmap, gauss)
    return heatmap


class MedicalSegmentationDataset(Dataset):
    """
    PyTorch Dataset for interactive medical image segmentation.

    Expects a JSON index file listing image/mask pairs.  Each entry may
    optionally include windowing parameters for CT images.

    JSON format::

        [
            {
                "image": "path/to/image.nii.gz",
                "mask":  "path/to/mask.nii.gz",
                "modality": "CT",
                "window_center": 40,
                "window_width": 400
            },
            ...
        ]

    For each sample the dataset returns a dict with keys:
        - ``image``   : FloatTensor of shape (3, H, W) — image + 2 click maps
        - ``mask``    : LongTensor of shape (H, W)
        - ``meta``    : dict with auxiliary information
    """

    def __init__(
        self,
        index_file: str,
        image_size: Tuple[int, int] = (512, 512),
        num_positive_clicks: int = 3,
        num_negative_clicks: int = 3,
        max_interaction_rounds: int = 5,
        slice_axis: int = 0,
        augment: bool = True,
        split: str = "train",
    ):
        self.image_size = image_size
        self.num_positive_clicks = num_positive_clicks
        self.num_negative_clicks = num_negative_clicks
        self.max_interaction_rounds = max_interaction_rounds
        self.slice_axis = slice_axis
        self.augment = augment and split == "train"
        self.split = split

        with open(index_file) as f:
            entries = json.load(f)

        self.samples: List[Dict[str, Any]] = []
        for entry in entries:
            img_path = entry["image"]
            msk_path = entry["mask"]
            if not (os.path.exists(img_path) and os.path.exists(msk_path)):
                continue
            volume, _ = load_nifti_volume(img_path)
            mask_vol, _ = load_nifti_volume(msk_path)
            wc = entry.get("window_center")
            ww = entry.get("window_width")
            volume_norm = normalize_intensity(volume, wc, ww)
            mask_bin = (mask_vol > 0).astype(np.uint8)

            slices = extract_2d_slices(volume_norm, mask_bin, axis=slice_axis)
            for img_sl, msk_sl, sl_idx in slices:
                self.samples.append(
                    {
                        "image": img_sl,
                        "mask": msk_sl,
                        "slice_index": sl_idx,
                        "source": img_path,
                        "modality": entry.get("modality", "unknown"),
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        img = sample["image"].copy()
        msk = sample["mask"].copy()

        # Resize to target resolution
        h, w = self.image_size
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (w, h), interpolation=cv2.INTER_NEAREST)

        # Optional data augmentation
        if self.augment:
            img, msk = self._augment(img, msk)

        # Simulate interactive clicks
        pos_clicks, neg_clicks = simulate_clicks(
            msk,
            num_positive=self.num_positive_clicks,
            num_negative=self.num_negative_clicks,
        )
        pos_map = clicks_to_heatmap(pos_clicks, h, w)
        neg_map = clicks_to_heatmap(neg_clicks, h, w)

        # Stack: image channel + positive click map + negative click map
        input_tensor = torch.from_numpy(
            np.stack([img, pos_map, neg_map], axis=0)
        ).float()
        mask_tensor = torch.from_numpy(msk.astype(np.int64))

        return {
            "image": input_tensor,
            "mask": mask_tensor,
            "meta": {
                "source": sample["source"],
                "slice_index": sample["slice_index"],
                "modality": sample["modality"],
                "pos_clicks": pos_clicks,
                "neg_clicks": neg_clicks,
            },
        }

    def _augment(
        self, img: np.ndarray, msk: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentations to image and mask."""
        # Random horizontal flip
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
            msk = np.fliplr(msk).copy()

        # Random vertical flip
        if random.random() < 0.3:
            img = np.flipud(img).copy()
            msk = np.flipud(msk).copy()

        # Random brightness / contrast jitter
        if random.random() < 0.5:
            alpha = random.uniform(0.8, 1.2)  # contrast
            beta = random.uniform(-0.1, 0.1)  # brightness
            img = np.clip(alpha * img + beta, 0.0, 1.0)

        # Random Gaussian noise
        if random.random() < 0.3:
            noise = np.random.normal(0, 0.02, img.shape).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)

        return img.astype(np.float32), msk
