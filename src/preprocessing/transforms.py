"""Albumentations pipelines shared by the dataloader and deep inference."""

from __future__ import annotations

from typing import Any, Dict

import albumentations as A
import cv2
import numpy as np


def _resize(height: int, width: int) -> A.BasicTransform:
    """Build a resize op that accepts both old and new Albumentations signatures.

    Args:
        height: Output height in pixels.
        width: Output width in pixels.

    Returns:
        An Albumentations resize transform.
    """
    try:
        return A.Resize(height=height, width=width, interpolation=cv2.INTER_LINEAR)
    except TypeError:
        return A.Resize(size=(height, width))


def _random_resized_crop(height: int, width: int, scale: tuple[float, float]) -> A.BasicTransform:
    """Build a random resized crop compatible with Albumentations 1.x and 2.x.

    Args:
        height: Output height.
        width: Output width.
        scale: Minimum and maximum area scale of the sampled crop.

    Returns:
        An Albumentations random-resized-crop transform.
    """
    try:
        return A.RandomResizedCrop(size=(height, width), scale=scale, ratio=(0.9, 1.1))
    except TypeError:
        return A.RandomResizedCrop(height=height, width=width, scale=scale, ratio=(0.9, 1.1))


def _color_jitter(jitter: Dict[str, float]) -> A.BasicTransform:
    """Build a color jitter transform with a brightness/contrast fallback.

    Args:
        jitter: Mapping with ``brightness``, ``contrast``, ``saturation``, and ``hue``.

    Returns:
        A single Albumentations transform.
    """
    if hasattr(A, "ColorJitter"):
        return A.ColorJitter(
            brightness=jitter["brightness"],
            contrast=jitter["contrast"],
            saturation=jitter["saturation"],
            hue=jitter["hue"],
            p=0.5,
        )
    return A.Compose(
        [
            A.RandomBrightnessContrast(
                brightness_limit=jitter["brightness"],
                contrast_limit=jitter["contrast"],
                p=1.0,
            ),
            A.HueSaturationValue(
                hue_shift_limit=int(jitter["hue"] * 180),
                sat_shift_limit=int(jitter["saturation"] * 30),
                val_shift_limit=int(jitter["brightness"] * 30),
                p=1.0,
            ),
        ],
        p=0.5,
    )


def build_transforms(config: Dict[str, Any], train: bool) -> A.Compose:
    """Create the train or evaluation augmentation pipeline.

    Spatial transforms are applied to the image and the mask. Normalization
    uses the ImageNet statistics from the config and does not change the mask.
    The dataset converts the NumPy outputs to tensors itself so the code does
    not depend on a specific ``ToTensorV2`` version.

    Args:
        config: Full experiment configuration.
        train: When ``True``, include crop, flip, and color jitter.

    Returns:
        Albumentations compose that expects ``image`` and ``mask``.
    """
    height = int(config["image"]["height"])
    width = int(config["image"]["width"])
    augment = config["augmentation"]
    if train:
        scale = tuple(float(value) for value in augment["random_crop_scale"])
        geometric = [
            _random_resized_crop(height, width, scale),  # type: ignore[arg-type]
            A.HorizontalFlip(p=float(augment["horizontal_flip_p"])),
            A.VerticalFlip(p=float(augment["vertical_flip_p"])),
            _color_jitter(augment["color_jitter"]),
        ]
    else:
        geometric = [_resize(height, width)]

    return A.Compose(
        [
            *geometric,
            A.Normalize(
                mean=list(config["image"]["mean"]),
                std=list(config["image"]["std"]),
                max_pixel_value=255.0,
            ),
        ]
    )


def numpy_to_tensors(image: np.ndarray, mask: np.ndarray):
    """Convert an Albumentations sample into channel-first tensors.

    Args:
        image: Float image ``(H, W, 3)`` after normalization.
        mask: Class-index mask ``(H, W)``.

    Returns:
        Tuple ``(image_tensor, mask_tensor)`` with shapes ``(3, H, W)`` and ``(H, W)``.
    """
    import torch

    image_tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
    mask_tensor = torch.from_numpy(np.rint(np.ascontiguousarray(mask))).long()
    return image_tensor, mask_tensor
