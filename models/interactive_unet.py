"""
Interactive UNet Baseline Model.

Architecture: U-Net with a 3-channel input (image + positive click map +
negative click map).  A lightweight attention gate is applied at each skip
connection so the network can focus on the region of interest indicated by
the user clicks.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBnRelu(nn.Module):
    """Conv2d → BatchNorm2d → ReLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    """Two consecutive ConvBnRelu blocks (standard U-Net encoder/decoder unit)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBnRelu(in_channels, out_channels),
            ConvBnRelu(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """
    Attention gate as proposed in Attention U-Net (Oktay et al., 2018).

    Combines a gating signal (from the decoder) with a skip-connection
    feature map (from the encoder) to produce an attention coefficient.
    """

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(
        self, g: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            g: gating signal from the decoder, shape (B, f_g, H', W').
            x: skip-connection feature map, shape (B, f_l, H, W).

        Returns:
            Attended feature map with the same shape as *x*.
        """
        g_up = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        g1 = self.w_g(g_up)
        x1 = self.w_x(x)
        psi = F.relu(g1 + x1, inplace=True)
        psi = self.psi(psi)
        return x * psi


class UpBlock(nn.Module):
    """Decoder up-sampling block: bilinear upsample → attention gate → double conv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.att = AttentionGate(
                f_g=in_channels, f_l=skip_channels, f_int=skip_channels // 2
            )
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor
    ) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        if self.use_attention:
            skip = self.att(x, skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Interactive U-Net
# ---------------------------------------------------------------------------

class InteractiveUNet(nn.Module):
    """
    Interactive U-Net for medical image segmentation.

    Input channels:
        - Channel 0: normalised grayscale image
        - Channel 1: positive click Gaussian heatmap
        - Channel 2: negative click Gaussian heatmap

    The positive / negative heatmaps encode user interaction so that the
    network can condition its prediction on user-provided guidance.

    Args:
        in_channels: number of input channels (default 3).
        num_classes: number of output classes (default 2 for binary).
        base_filters: number of feature maps in the first encoder stage.
        depth: number of encoder/decoder stages.
        use_attention: whether to use attention gates on skip connections.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_filters: int = 64,
        depth: int = 4,
        use_attention: bool = True,
    ) -> None:
        super().__init__()

        self.depth = depth
        filters: List[int] = [base_filters * (2 ** i) for i in range(depth + 1)]

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = in_channels
        for f in filters[:-1]:
            self.encoders.append(DoubleConv(in_ch, f))
            self.pools.append(nn.MaxPool2d(2))
            in_ch = f

        # Bottleneck
        self.bottleneck = DoubleConv(filters[-2], filters[-1])

        # Decoder
        self.ups = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.ups.append(
                UpBlock(
                    in_channels=filters[i + 1],
                    skip_channels=filters[i],
                    out_channels=filters[i],
                    use_attention=use_attention,
                )
            )

        # Segmentation head
        self.head = nn.Conv2d(filters[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input tensor of shape (B, in_channels, H, W).

        Returns:
            Logit tensor of shape (B, num_classes, H, W).
        """
        skips: List[torch.Tensor] = []
        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)

        return self.head(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probability map (B, num_classes, H, W)."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary or multi-class segmentation.

    Args:
        smooth: smoothing term to avoid division by zero.
        ignore_index: class index to ignore (e.g. background = 0).
    """

    def __init__(self, smooth: float = 1.0, ignore_index: Optional[int] = None) -> None:
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)

        # One-hot encode targets: (B, C, H, W)
        one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()

        dice_total = torch.tensor(0.0, device=logits.device)
        count = 0
        for c in range(num_classes):
            if self.ignore_index is not None and c == self.ignore_index:
                continue
            pred_c = probs[:, c]
            true_c = one_hot[:, c]
            intersection = (pred_c * true_c).sum()
            union = pred_c.sum() + true_c.sum()
            dice_total = dice_total + (2.0 * intersection + self.smooth) / (union + self.smooth)
            count += 1

        return 1.0 - dice_total / max(count, 1)


class CombinedLoss(nn.Module):
    """
    Combination of cross-entropy and Dice loss.

    Args:
        ce_weight: weight for cross-entropy loss.
        dice_weight: weight for Dice loss.
        class_weights: optional per-class weights for cross-entropy.
    """

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice = DiceLoss(ignore_index=0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(
            logits, targets
        )
