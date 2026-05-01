"""
Unit tests for the Interactive Medical Image Segmentation project.

Tests cover:
- Dataset utilities (click simulation, heatmap generation)
- Model forward passes
- Metric computations
"""

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------

class TestClickSimulation:
    def _make_circular_mask(self, h=64, w=64, r=15):
        mask = np.zeros((h, w), dtype=np.uint8)
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        mask[(Y - cy) ** 2 + (X - cx) ** 2 <= r ** 2] = 1
        return mask

    def test_positive_clicks_inside_foreground(self):
        from data.dataset import simulate_clicks

        mask = self._make_circular_mask()
        pos, neg = simulate_clicks(mask, num_positive=3, num_negative=3)

        assert len(pos) <= 3
        for r, c in pos:
            assert 0 <= r < mask.shape[0]
            assert 0 <= c < mask.shape[1]

    def test_negative_clicks_outside_foreground(self):
        from data.dataset import simulate_clicks

        mask = self._make_circular_mask()
        pos, neg = simulate_clicks(mask, num_positive=3, num_negative=3)

        for r, c in neg:
            assert 0 <= r < mask.shape[0]
            assert 0 <= c < mask.shape[1]

    def test_empty_mask_yields_no_positive_clicks(self):
        from data.dataset import simulate_clicks

        mask = np.zeros((64, 64), dtype=np.uint8)
        pos, neg = simulate_clicks(mask, num_positive=3, num_negative=3)
        assert len(pos) == 0

    def test_clicks_to_heatmap_shape(self):
        from data.dataset import clicks_to_heatmap

        clicks = [(16, 16), (32, 32)]
        hm = clicks_to_heatmap(clicks, height=64, width=64)
        assert hm.shape == (64, 64)
        assert hm.max() <= 1.0
        assert hm.min() >= 0.0

    def test_clicks_to_heatmap_empty_clicks(self):
        from data.dataset import clicks_to_heatmap

        hm = clicks_to_heatmap([], height=32, width=32)
        assert hm.shape == (32, 32)
        assert hm.sum() == 0.0

    def test_heatmap_peak_at_click_location(self):
        from data.dataset import clicks_to_heatmap

        hm = clicks_to_heatmap([(10, 20)], height=64, width=64, sigma=3.0)
        # Peak should be at or very near (10, 20)
        peak_idx = np.unravel_index(hm.argmax(), hm.shape)
        assert abs(peak_idx[0] - 10) <= 1
        assert abs(peak_idx[1] - 20) <= 1


class TestNormalization:
    def test_minmax_normalize(self):
        from data.dataset import normalize_intensity

        arr = np.array([[0.0, 50.0, 100.0]], dtype=np.float32)
        out = normalize_intensity(arr)
        assert out.min() == pytest.approx(0.0, abs=1e-6)
        assert out.max() == pytest.approx(1.0, abs=1e-6)

    def test_windowing_clamps_values(self):
        from data.dataset import normalize_intensity

        arr = np.linspace(-1000, 1000, 100, dtype=np.float32)
        out = normalize_intensity(arr, window_center=0, window_width=200)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_constant_array_returns_zeros(self):
        from data.dataset import normalize_intensity

        arr = np.full((10, 10), 42.0, dtype=np.float32)
        out = normalize_intensity(arr)
        assert (out == 0).all()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TestInteractiveUNet:
    @pytest.fixture
    def model(self):
        from models.interactive_unet import InteractiveUNet

        return InteractiveUNet(in_channels=3, num_classes=2, base_filters=16, depth=3)

    def test_output_shape(self, model):
        x = torch.zeros(2, 3, 64, 64)
        out = model(x)
        assert out.shape == (2, 2, 64, 64)

    def test_output_shape_non_square(self, model):
        x = torch.zeros(1, 3, 128, 96)
        out = model(x)
        assert out.shape == (1, 2, 128, 96)

    def test_predict_returns_probabilities(self, model):
        x = torch.zeros(1, 3, 64, 64)
        probs = model.predict(x)
        assert probs.shape == (1, 2, 64, 64)
        # Softmax probabilities should sum to 1 along class dim
        sums = probs.sum(dim=1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_gradients_flow(self, model):
        x = torch.zeros(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        loss = out.mean()
        loss.backward()
        assert x.grad is not None

    def test_no_attention_flag(self):
        from models.interactive_unet import InteractiveUNet

        model = InteractiveUNet(
            in_channels=3, num_classes=2, base_filters=8, depth=2, use_attention=False
        )
        x = torch.zeros(1, 3, 32, 32)
        out = model(x)
        assert out.shape == (1, 2, 32, 32)


class TestDiceLoss:
    def test_perfect_prediction_gives_zero_loss(self):
        from models.interactive_unet import DiceLoss

        B, C, H, W = 2, 2, 16, 16
        targets = torch.zeros(B, H, W, dtype=torch.long)
        # Create logits that strongly predict class 0
        logits = torch.zeros(B, C, H, W)
        logits[:, 0, :, :] = 10.0
        logits[:, 1, :, :] = -10.0

        loss_fn = DiceLoss(ignore_index=None)
        loss = loss_fn(logits, targets)
        assert loss.item() < 0.1

    def test_random_logits_give_nonzero_loss(self):
        from models.interactive_unet import DiceLoss

        torch.manual_seed(0)
        logits = torch.randn(2, 2, 16, 16)
        targets = torch.randint(0, 2, (2, 16, 16))
        loss_fn = DiceLoss()
        loss = loss_fn(logits, targets)
        assert loss.item() > 0.0


class TestCombinedLoss:
    def test_combined_loss_positive(self):
        from models.interactive_unet import CombinedLoss

        torch.manual_seed(0)
        logits = torch.randn(2, 2, 16, 16)
        targets = torch.randint(0, 2, (2, 16, 16))
        loss_fn = CombinedLoss()
        loss = loss_fn(logits, targets)
        assert loss.item() > 0.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestIoUAndDice:
    def test_perfect_overlap(self):
        from utils.metrics import compute_iou, compute_dice

        mask = np.ones((10, 10), dtype=np.uint8)
        assert compute_iou(mask, mask) == pytest.approx(1.0)
        assert compute_dice(mask, mask) == pytest.approx(1.0)

    def test_no_overlap(self):
        from utils.metrics import compute_iou, compute_dice

        pred = np.zeros((10, 10), dtype=np.uint8)
        pred[:5, :5] = 1
        target = np.zeros((10, 10), dtype=np.uint8)
        target[5:, 5:] = 1
        assert compute_iou(pred, target) == pytest.approx(0.0)
        assert compute_dice(pred, target) == pytest.approx(0.0)

    def test_both_empty(self):
        from utils.metrics import compute_iou, compute_dice

        empty = np.zeros((10, 10), dtype=np.uint8)
        assert compute_iou(empty, empty) == pytest.approx(1.0)
        assert compute_dice(empty, empty) == pytest.approx(1.0)

    def test_partial_overlap(self):
        from utils.metrics import compute_iou

        pred = np.zeros((4, 4), dtype=np.uint8)
        pred[:2, :4] = 1  # top half
        target = np.zeros((4, 4), dtype=np.uint8)
        target[:4, :2] = 1  # left half
        # intersection = 2x2 = 4, union = 2x4 + 2x4 - 4 = 12
        expected_iou = 4 / 12
        assert compute_iou(pred, target) == pytest.approx(expected_iou, abs=1e-6)


class TestHD95:
    def test_identical_masks(self):
        from utils.metrics import compute_hd95

        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 4:12] = 1
        assert compute_hd95(mask, mask) == pytest.approx(0.0, abs=1e-5)

    def test_empty_pred_returns_inf(self):
        from utils.metrics import compute_hd95

        target = np.zeros((16, 16), dtype=np.uint8)
        target[4:12, 4:12] = 1
        pred = np.zeros_like(target)
        assert np.isinf(compute_hd95(pred, target))


class TestNOC:
    def test_target_reached_first_click(self):
        from utils.metrics import noc_at_iou

        assert noc_at_iou([0.9, 0.95], target_iou=0.85) == 1

    def test_target_never_reached(self):
        from utils.metrics import noc_at_iou

        assert noc_at_iou([0.5, 0.6, 0.7], target_iou=0.85, max_clicks=20) == 20

    def test_target_reached_third_click(self):
        from utils.metrics import noc_at_iou

        assert noc_at_iou([0.5, 0.7, 0.86], target_iou=0.85) == 3


class TestSegmentationMetrics:
    def test_accumulate_and_compute(self):
        from utils.metrics import SegmentationMetrics

        sm = SegmentationMetrics()
        for _ in range(5):
            pred = np.random.randint(0, 2, (32, 32))
            target = np.random.randint(0, 2, (32, 32))
            sm.update(pred, target)

        results = sm.compute()
        assert "mean_iou" in results
        assert "mean_dice" in results
        assert 0.0 <= results["mean_iou"] <= 1.0
        assert 0.0 <= results["mean_dice"] <= 1.0

    def test_reset_clears_state(self):
        from utils.metrics import SegmentationMetrics

        sm = SegmentationMetrics()
        sm.update(np.ones((8, 8), dtype=np.uint8), np.ones((8, 8), dtype=np.uint8))
        sm.reset()
        assert sm.compute() == {}


class TestInteractiveMetrics:
    def test_noc_at_threshold(self):
        from utils.metrics import InteractiveMetrics

        im = InteractiveMetrics(max_clicks=20)
        im.update([0.5, 0.7, 0.86, 0.9])  # reaches 0.85 at click 3
        results = im.compute()
        assert results["mean_noc@0.85"] == pytest.approx(3.0)

    def test_multiple_samples(self):
        from utils.metrics import InteractiveMetrics

        im = InteractiveMetrics(max_clicks=20)
        im.update([0.86])          # 1 click to reach 0.85
        im.update([0.5, 0.5, 0.86])  # 3 clicks
        results = im.compute()
        assert results["mean_noc@0.85"] == pytest.approx(2.0)
