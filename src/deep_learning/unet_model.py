"""U-Net and an optional torchvision DeepLabV3 wrapper."""

from __future__ import annotations

import logging
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("uavseg.model")


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Create the block.

        Args:
            in_channels: Input channel count.
            out_channels: Output channel count.
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the two convolutions.

        Args:
            x: Input tensor ``(N, C, H, W)``.

        Returns:
            Tensor ``(N, out_channels, H, W)``.
        """
        return self.block(x)


class UNet(nn.Module):
    """Standard encoder-decoder U-Net with skip connections and BatchNorm.

    The forward pass pads the input to a multiple of 16 so four pooling
    stages stay aligned, then crops the logits back to the original size.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 6, base_channels: int = 32) -> None:
        """Build the network.

        Args:
            in_channels: Number of input image channels.
            num_classes: Number of output classes.
            base_channels: Width of the first encoder stage. Later stages double it.
        """
        super().__init__()
        channels = [base_channels * (2 ** level) for level in range(5)]
        c1, c2, c3, c4, c5 = channels
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(c4, c5)
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 + c4, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 + c3, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 + c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 + c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    @staticmethod
    def _align(upsampled: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Match the upsampled map to the skip connection spatial size.

        Args:
            upsampled: Decoder feature map.
            skip: Encoder feature map.

        Returns:
            ``upsampled`` resized when the two spatial sizes differ.
        """
        if upsampled.shape[-2:] != skip.shape[-2:]:
            upsampled = F.interpolate(upsampled, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return upsampled

    def _forward_aligned(self, x: torch.Tensor) -> torch.Tensor:
        """Run the encoder-decoder on a spatially aligned tensor.

        Args:
            x: Input already padded to a multiple of 16.

        Returns:
            Logits ``(N, num_classes, H, W)``.
        """
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        skip4 = self.enc4(self.pool(skip3))
        bottleneck = self.bottleneck(self.pool(skip4))
        decoded4 = self.dec4(torch.cat([self._align(self.up4(bottleneck), skip4), skip4], dim=1))
        decoded3 = self.dec3(torch.cat([self._align(self.up3(decoded4), skip3), skip3], dim=1))
        decoded2 = self.dec2(torch.cat([self._align(self.up2(decoded3), skip2), skip2], dim=1))
        decoded1 = self.dec1(torch.cat([self._align(self.up1(decoded2), skip1), skip1], dim=1))
        return self.head(decoded1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict per-pixel logits.

        Args:
            x: Image batch ``(N, in_channels, H, W)``.

        Returns:
            Logits ``(N, num_classes, H, W)`` at the input resolution.
        """
        height, width = x.shape[-2:]
        pad_h = (16 - height % 16) % 16
        pad_w = (16 - width % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        logits = self._forward_aligned(x)
        return logits[..., :height, :width]


class DeepLabV3Wrapper(nn.Module):
    """torchvision DeepLabV3 that returns a single logit tensor.

    torchvision ships DeepLabV3 (ASPP on a ResNet backbone), which is the
    advanced baseline selectable through ``deep_learning.model: deeplabv3``.
    """

    def __init__(self, model: nn.Module) -> None:
        """Wrap a torchvision segmentation module.

        Args:
            model: Module whose forward returns a dict with key ``out``.
        """
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the main segmentation logits.

        Args:
            x: Image batch ``(N, 3, H, W)``.

        Returns:
            Logits ``(N, num_classes, H, W)``.
        """
        output = self.model(x)
        if isinstance(output, dict):
            return output["out"]
        return output


def _build_deeplab(num_classes: int, pretrained_backbone: bool) -> nn.Module:
    """Construct torchvision DeepLabV3-ResNet50.

    Args:
        num_classes: Output classes. This replaces the classifier head.
        pretrained_backbone: Load ImageNet ResNet weights when ``True``.
            Segmentation weights are not loaded, because they are trained for
            21 COCO classes.

    Returns:
        Wrapped DeepLabV3 module.
    """
    from torchvision.models.segmentation import deeplabv3_resnet50

    kwargs: Dict[str, Any] = {"num_classes": num_classes}
    try:
        backbone_weights = None
        if pretrained_backbone:
            from torchvision.models import ResNet50_Weights

            backbone_weights = ResNet50_Weights.DEFAULT
        model = deeplabv3_resnet50(
            weights=None,
            weights_backbone=backbone_weights,
            aux_loss=False,
            **kwargs,
        )
    except TypeError:
        model = deeplabv3_resnet50(pretrained=False, num_classes=num_classes)
    return DeepLabV3Wrapper(model)


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Build the segmentation network named in the config.

    Args:
        config: Full experiment configuration.

    Returns:
        ``UNet`` or wrapped DeepLabV3 in train mode.

    Raises:
        ValueError: If ``deep_learning.model`` is unknown.
    """
    spec = config["deep_learning"]
    name = str(spec.get("model", "unet")).lower()
    num_classes = int(config["classes"]["num_classes"])
    if name == "unet":
        model: nn.Module = UNet(
            in_channels=int(spec.get("in_channels", 3)),
            num_classes=num_classes,
            base_channels=int(spec.get("base_channels", 32)),
        )
    elif name in {"deeplabv3", "deeplabv3plus", "deeplabv3+"}:
        model = _build_deeplab(
            num_classes=num_classes,
            pretrained_backbone=bool(spec.get("pretrained_backbone", False)),
        )
    else:
        raise ValueError(f"Unknown model '{name}'. Use 'unet' or 'deeplabv3'.")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    logger.info("Built %s with %d parameters.", name, parameter_count)
    return model
