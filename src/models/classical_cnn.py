"""
classical_cnn.py
================
Classical CNN Backbone for Hybrid QC-CNN.

Implements multiple backbone options:
- Custom lightweight CNN (primary)
- ResNet-18 (pretrained transfer learning)
- EfficientNet-B0

The backbone extracts spatial features from traffic sign images
before feeding to the quantum layer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Building Blocks
# ─────────────────────────────────────────────────────────────────────────────

class ConvBNReLU(nn.Module):
    """Conv2D + BatchNorm + ReLU block."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """
    Residual block for improved gradient flow.
    Used in the custom CNN backbone.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(channels, channels),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.
    Helps focus on discriminative feature channels.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.se(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


# ─────────────────────────────────────────────────────────────────────────────
# Custom Lightweight CNN
# ─────────────────────────────────────────────────────────────────────────────

class TrafficSignCNN(nn.Module):
    """
    Lightweight custom CNN backbone optimized for traffic sign recognition.

    Architecture:
        Input: [B, 3, 32, 32]
        Stage 1: Conv(32) → BN → ReLU → MaxPool → ResBlock   → SE
        Stage 2: Conv(64) → BN → ReLU → MaxPool → ResBlock   → SE
        Stage 3: Conv(128)→ BN → ReLU → MaxPool → ResBlock   → SE
        Stage 4: AdaptiveAvgPool → Flatten → Linear → Feature [B, feature_dim]

    Parameters:
        in_channels (int): Input channels (3 for RGB)
        conv_channels (list): Feature channels per stage
        feature_dim (int): Output feature dimension
        dropout_rate (float): Dropout probability
        use_se (bool): Use Squeeze-and-Excitation blocks
    """

    def __init__(self,
                 in_channels: int = 3,
                 conv_channels: List[int] = [32, 64, 128],
                 feature_dim: int = 256,
                 dropout_rate: float = 0.3,
                 use_se: bool = True):
        super().__init__()

        self.feature_dim = feature_dim
        channels = [in_channels] + conv_channels

        # Build stages
        stages = []
        for i in range(len(conv_channels)):
            stage = nn.Sequential(
                ConvBNReLU(channels[i], channels[i + 1]),
                ConvBNReLU(channels[i + 1], channels[i + 1]),
                nn.MaxPool2d(2, 2),
                ResidualBlock(channels[i + 1]),
            )
            if use_se:
                stage.add_module('se', SEBlock(channels[i + 1]))
            stages.append(stage)

        self.stages = nn.ModuleList(stages)

        # Global Average Pooling + projection
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_channels[-1], feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Kaiming/He initialization for CNN layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                         nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract CNN features.

        Args:
            x: Input images [B, 3, 32, 32]

        Returns:
            Feature vectors [B, feature_dim]
        """
        for stage in self.stages:
            x = stage(x)
        x = self.gap(x)
        x = self.projection(x)
        return x

    @property
    def output_dim(self) -> int:
        return self.feature_dim


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Scale CNN (captures features at multiple resolutions)
# ─────────────────────────────────────────────────────────────────────────────

class MultiScaleCNN(nn.Module):
    """
    Multi-Scale CNN Backbone for traffic sign recognition.
    Processes features at multiple spatial scales and concatenates.

    Inspired by Inception architecture, optimized for small images.
    """

    def __init__(self, in_channels: int = 3, feature_dim: int = 256):
        super().__init__()

        # Scale 1: 1×1 conv
        self.branch1 = ConvBNReLU(in_channels, 32, kernel=1, padding=0)

        # Scale 2: 3×3 conv
        self.branch2 = nn.Sequential(
            ConvBNReLU(in_channels, 32, kernel=1, padding=0),
            ConvBNReLU(32, 64, kernel=3, padding=1)
        )

        # Scale 3: 5×5 conv (decomposed)
        self.branch3 = nn.Sequential(
            ConvBNReLU(in_channels, 32, kernel=1, padding=0),
            ConvBNReLU(32, 48, kernel=3, padding=1),
            ConvBNReLU(48, 64, kernel=3, padding=1)
        )

        # Scale 4: Pool branch
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            ConvBNReLU(in_channels, 32, kernel=1, padding=0)
        )

        concat_channels = 32 + 64 + 64 + 32  # = 192
        self.fusion = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBNReLU(concat_channels, 128),
            nn.MaxPool2d(2),
            ConvBNReLU(128, 256),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True)
        )

        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        x = torch.cat([b1, b2, b3, b4], dim=1)
        return self.fusion(x)

    @property
    def output_dim(self):
        return self.feature_dim


# ─────────────────────────────────────────────────────────────────────────────
# Pretrained Backbone Wrappers
# ─────────────────────────────────────────────────────────────────────────────

class ResNet18Backbone(nn.Module):
    """
    ResNet-18 backbone with custom head for traffic sign features.
    Uses ImageNet pretrained weights with fine-tuning support.
    """

    def __init__(self, feature_dim: int = 256, pretrained: bool = True,
                 freeze_layers: int = 0):
        super().__init__()
        import torchvision.models as models

        resnet = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )

        # Remove final FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Freeze early layers if specified
        if freeze_layers > 0:
            layers = list(self.backbone.children())
            for layer in layers[:freeze_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

        # Custom projection head
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True)
        )

        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ResNet expects 224×224; upsample if needed
        if x.shape[-1] < 32:
            x = F.interpolate(x, size=(64, 64), mode='bilinear',
                              align_corners=False)
        x = self.backbone(x)
        return self.head(x)

    @property
    def output_dim(self):
        return self.feature_dim


# ─────────────────────────────────────────────────────────────────────────────
# Backbone Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_backbone(backbone_config: dict) -> nn.Module:
    """
    Factory function to build backbone from config.

    Args:
        backbone_config: Configuration dictionary

    Returns:
        Backbone module
    """
    name = backbone_config.get("name", "custom_cnn")
    feature_dim = backbone_config.get("feature_dim", 256)
    dropout = backbone_config.get("dropout_rate", 0.3)
    pretrained = backbone_config.get("pretrained", False)

    if name == "custom_cnn":
        return TrafficSignCNN(
            conv_channels=backbone_config.get("conv_channels", [32, 64, 128]),
            feature_dim=feature_dim,
            dropout_rate=dropout,
        )
    elif name == "multiscale_cnn":
        return MultiScaleCNN(feature_dim=feature_dim)
    elif name == "resnet18":
        return ResNet18Backbone(
            feature_dim=feature_dim,
            pretrained=pretrained
        )
    else:
        raise ValueError(f"Unknown backbone: {name}")
