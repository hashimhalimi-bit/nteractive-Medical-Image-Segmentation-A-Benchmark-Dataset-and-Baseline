# Interactive Medical Image Segmentation: A Benchmark Dataset and Baseline

This repository provides the benchmark dataset utilities and baseline model for **interactive medical image segmentation**. The framework simulates a human-in-the-loop annotation workflow in which a model progressively refines its segmentation prediction as a user supplies corrective click annotations.

---

## Overview

Interactive segmentation methods allow annotators to guide a model by placing positive (foreground) and negative (background) clicks on an image. The model uses these clicks alongside the image to produce and iteratively improve a segmentation mask.

Key contributions of this benchmark:

| Contribution | Description |
|---|---|
| **Benchmark dataset utilities** | JSON-driven data loading for NIfTI/DICOM medical volumes with automatic 2D slice extraction |
| **Click simulation** | Reproducible sampling of positive/negative clicks from foreground/background regions |
| **Baseline model** | Attention U-Net that accepts the image together with Gaussian click heatmaps as a 3-channel input |
| **Evaluation protocol** | NOC@IoU (Number of Clicks to reach a target IoU), mean IoU, mean Dice, and HD95 |

---

## Repository Structure

```
.
├── configs/
│   └── default.yaml          # Default hyper-parameters
├── data/
│   ├── __init__.py
│   └── dataset.py            # Dataset, slice extraction, click simulation
├── models/
│   ├── __init__.py
│   └── interactive_unet.py   # Attention U-Net baseline + loss functions
├── utils/
│   ├── __init__.py
│   └── metrics.py            # IoU, Dice, HD95, NOC@IoU metrics
├── tests/
│   └── test_benchmark.py     # Unit tests
├── train.py                  # Training entry-point
├── eval.py                   # Evaluation entry-point
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/hashimhalimi-bit/nteractive-Medical-Image-Segmentation-A-Benchmark-Dataset-and-Baseline.git
cd nteractive-Medical-Image-Segmentation-A-Benchmark-Dataset-and-Baseline
pip install -r requirements.txt
```

Python ≥ 3.8 and PyTorch ≥ 1.10 are required.

---

## Dataset Format

The data loader expects a JSON index file that lists image/mask pairs. Each entry may optionally include CT windowing parameters:

```json
[
    {
        "image":         "path/to/volume.nii.gz",
        "mask":          "path/to/mask.nii.gz",
        "modality":      "CT",
        "window_center": 40,
        "window_width":  400
    }
]
```

Supported formats: NIfTI (`.nii`, `.nii.gz`) — any format readable by **SimpleITK**.

The dataset automatically:
1. Loads the 3-D volume and normalises intensities to `[0, 1]`.
2. Extracts 2-D axial (or coronal / sagittal) slices that contain sufficient foreground.
3. Resizes each slice to the configured resolution (default `512 × 512`).
4. Simulates user clicks and converts them to Gaussian heatmaps.

---

## Baseline Model

The baseline is an **Attention U-Net** (`models/interactive_unet.py`) with:

- **Input**: 3 channels — normalised grayscale image + positive click heatmap + negative click heatmap.
- **Encoder**: configurable depth (`depth=4`) with `base_filters=64` doubling at each stage.
- **Skip connections**: attention gates that focus features on the region of interest.
- **Output**: 2-class logit map (background / foreground) at the original resolution.

### Loss Function

Training uses a combination of cross-entropy and soft Dice loss:

```
L = w_CE × CE(logits, target) + w_Dice × (1 − Dice(softmax(logits), target))
```

Default weights: `w_CE = 0.5`, `w_Dice = 0.5`.

---

## Training

```bash
python train.py \
    --config    configs/default.yaml \
    --train_index data/train.json \
    --val_index   data/val.json   \
    --output_dir  checkpoints/run1
```

Key configuration options (`configs/default.yaml`):

| Parameter | Default | Description |
|---|---|---|
| `model.base_filters` | 64 | Feature maps in the first encoder stage |
| `model.depth` | 4 | Number of encoder/decoder stages |
| `model.use_attention` | true | Enable attention gates on skip connections |
| `training.epochs` | 100 | Total training epochs |
| `training.learning_rate` | 1e-4 | Initial learning rate |
| `training.lr_scheduler` | cosine | Learning rate schedule (`cosine`, `step`, `plateau`) |
| `data.num_positive_clicks` | 3 | Positive clicks per sample |
| `data.num_negative_clicks` | 3 | Negative clicks per sample |

TensorBoard logs are written to `<output_dir>/logs/`.

---

## Evaluation

```bash
python eval.py \
    --config      configs/default.yaml \
    --test_index  data/test.json \
    --checkpoint  checkpoints/run1/best_model.pt \
    --output_dir  results/run1
```

The evaluation script simulates up to `evaluation.interactive_rounds` click refinement rounds per image and reports:

| Metric | Description |
|---|---|
| `mean_iou` | Mean Intersection over Union across all test slices (final round) |
| `mean_dice` | Mean Dice coefficient (final round) |
| `mean_hd95` | Mean 95th-percentile Hausdorff distance in pixels |
| `mean_noc@0.75/0.80/0.85/0.90` | Mean clicks needed to reach 75 / 80 / 85 / 90 % IoU |

Results are saved to `<output_dir>/summary.json` (aggregated) and `per_sample_results.json` (per-slice).

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

The test suite covers click simulation, heatmap generation, normalization, model forward passes, and all metric computations — no GPU or real medical data required.

---

## Interactive Segmentation Protocol

At training time clicks are **simulated** by sampling random points from eroded foreground (positive) and near-boundary background (negative) regions.

At evaluation / inference time the click loop proceeds as follows:

1. The model is given an initial set of clicks and produces a prediction.
2. The largest error region (false-negative or false-positive) is identified.
3. A single corrective click is placed at a random position within that region.
4. The model is re-run with the augmented click set.
5. Steps 2–4 repeat for up to `max_clicks` rounds.

The **NOC@IoU** metric counts how many clicks were needed before the predicted IoU first crossed the target threshold.

---

## Citation

If you use this benchmark or baseline in your research, please cite:

```bibtex
@article{interactive_medseg_benchmark,
  title   = {Interactive Medical Image Segmentation: A Benchmark Dataset and Baseline},
  year    = {2024},
}
```

---

## License

This project is released under the [MIT License](LICENSE).
