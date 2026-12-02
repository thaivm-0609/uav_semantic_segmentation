"""Superpixel partitioning with SLIC or Mean Shift."""

from __future__ import annotations

import logging
from typing import Any, Dict

import cv2
import numpy as np
from skimage.segmentation import slic

logger = logging.getLogger("uavseg.superpixel")


def _color_connected_components(image: np.ndarray) -> np.ndarray:
    """Label 4-connected regions that share an identical RGB color.

    Mean Shift flattens each basin to a constant color. Connected components
    on that quantized image are the superpixels.

    Args:
        image: uint8 RGB image after mean-shift filtering.

    Returns:
        int32 label map of shape ``(H, W)``, starting at 0.
    """
    height, width = image.shape[:2]
    count = height * width
    parent = np.arange(count, dtype=np.int32)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    same_right = np.all(image[:, 1:] == image[:, :-1], axis=2)
    rows, cols = np.nonzero(same_right)
    for row, col in zip(rows.tolist(), cols.tolist()):
        start = row * width + col
        union(start, start + 1)

    same_down = np.all(image[1:] == image[:-1], axis=2)
    rows, cols = np.nonzero(same_down)
    for row, col in zip(rows.tolist(), cols.tolist()):
        start = row * width + col
        union(start, start + width)

    labels = np.empty(count, dtype=np.int32)
    root_to_id: Dict[int, int] = {}
    next_id = 0
    for index in range(count):
        root = find(index)
        if root not in root_to_id:
            root_to_id[root] = next_id
            next_id += 1
        labels[index] = root_to_id[root]
    return labels.reshape(height, width)


def slic_superpixels(
    image_rgb: np.ndarray,
    n_segments: int,
    compactness: float,
    sigma: float,
) -> np.ndarray:
    """Partition an image with SLIC.

    Args:
        image_rgb: uint8 RGB image.
        n_segments: Approximate number of superpixels.
        compactness: Balance between color similarity and spatial proximity.
        sigma: Gaussian smoothing applied before clustering.

    Returns:
        int32 label map starting at 0.
    """
    try:
        labels = slic(
            image_rgb,
            n_segments=int(n_segments),
            compactness=float(compactness),
            sigma=float(sigma),
            start_label=0,
            channel_axis=-1,
        )
    except TypeError:
        labels = slic(
            image_rgb,
            n_segments=int(n_segments),
            compactness=float(compactness),
            sigma=float(sigma),
            start_label=0,
            multichannel=True,
        )
    return labels.astype(np.int32)


def meanshift_superpixels(
    image_rgb: np.ndarray,
    spatial_radius: float,
    color_radius: float,
) -> np.ndarray:
    """Partition an image with OpenCV mean shift plus connected components.

    Args:
        image_rgb: uint8 RGB image.
        spatial_radius: Spatial window radius (``sp``).
        color_radius: Color window radius (``sr``).

    Returns:
        int32 label map starting at 0.
    """
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    filtered = cv2.pyrMeanShiftFiltering(
        bgr,
        sp=float(spatial_radius),
        sr=float(color_radius),
    )
    filtered_rgb = cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)
    return _color_connected_components(filtered_rgb)


def segment_superpixels(image_rgb: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
    """Run the superpixel method selected in the config.

    Args:
        image_rgb: uint8 RGB image.
        config: Full experiment configuration. The ``superpixel`` section is read.

    Returns:
        int32 label map of shape ``(H, W)``.

    Raises:
        ValueError: If ``superpixel.method`` is unknown or the image is empty.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Superpixels expect an RGB image, got shape {image_rgb.shape}")
    if min(image_rgb.shape[:2]) < 2:
        raise ValueError("Image is too small for superpixel segmentation.")

    options = config["superpixel"]
    method = str(options.get("method", "slic")).lower()
    if method == "slic":
        labels = slic_superpixels(
            image_rgb,
            n_segments=int(options["n_segments"]),
            compactness=float(options["compactness"]),
            sigma=float(options["sigma"]),
        )
    elif method in {"meanshift", "mean-shift", "mean_shift"}:
        shift = options["meanshift"]
        labels = meanshift_superpixels(
            image_rgb,
            spatial_radius=float(shift["spatial_radius"]),
            color_radius=float(shift["color_radius"]),
        )
    else:
        raise ValueError(f"Unknown superpixel method: {method}")

    logger.debug("Superpixel method=%s regions=%d", method, int(labels.max()) + 1)
    return labels
