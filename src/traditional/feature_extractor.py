"""Color and Gabor texture features pooled over superpixels."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

logger = logging.getLogger("uavseg.features")


def region_means(labels: np.ndarray, feature_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Average a dense feature map inside each superpixel.

    Args:
        labels: int label map ``(H, W)`` with non-negative ids.
        feature_map: float array ``(H, W)`` or ``(H, W, C)``.

    Returns:
        Tuple ``(means, counts)``. ``means`` has shape ``(max_id + 1, C)``.
        Empty ids have a zero row and a zero count.
    """
    if feature_map.ndim == 2:
        feature_map = feature_map[:, :, None]
    if feature_map.shape[:2] != labels.shape:
        raise ValueError("Feature map and superpixel labels must share spatial size.")

    flat_labels = labels.reshape(-1).astype(np.int64)
    flat_features = feature_map.reshape(-1, feature_map.shape[-1]).astype(np.float64)
    region_count = int(flat_labels.max()) + 1
    sums = np.zeros((region_count, flat_features.shape[1]), dtype=np.float64)
    counts = np.bincount(flat_labels, minlength=region_count).astype(np.float64)
    for channel in range(flat_features.shape[1]):
        sums[:, channel] = np.bincount(
            flat_labels,
            weights=flat_features[:, channel],
            minlength=region_count,
        )
    means = sums / np.maximum(counts[:, None], 1.0)
    return means, counts


class SuperpixelFeatureExtractor:
    """Extract mean Lab/HSV color and mean Gabor energy for every superpixel.

    The descriptor of one region is::

        [mean_c1, mean_c2, mean_c3, energy_filter_1, ..., energy_filter_K]

    Gabor energy is the mean of the squared filter response inside the region.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Build the Gabor filter bank described by ``config['features']``.

        Args:
            config: Full experiment configuration.
        """
        self.config = config
        feature_cfg = config["features"]
        self.color_space = str(feature_cfg.get("color_space", "lab")).lower()
        if self.color_space not in {"lab", "hsv"}:
            raise ValueError(f"color_space must be 'lab' or 'hsv', got {self.color_space}")
        gabor = feature_cfg["gabor"]
        self.kernels = self._build_kernels(
            frequencies=[float(value) for value in gabor["frequencies"]],
            thetas=[float(value) for value in gabor["thetas"]],
            kernel_size=int(gabor["kernel_size"]),
            sigma=float(gabor["sigma"]),
        )
        logger.debug(
            "Feature extractor color_space=%s gabor_filters=%d",
            self.color_space,
            len(self.kernels),
        )

    @staticmethod
    def _build_kernels(
        frequencies: List[float],
        thetas: List[float],
        kernel_size: int,
        sigma: float,
    ) -> List[np.ndarray]:
        """Create OpenCV Gabor kernels.

        Args:
            frequencies: Cycles per pixel. Wavelength is ``1 / frequency``.
            thetas: Orientations in degrees.
            kernel_size: Odd kernel width and height.
            sigma: Gaussian envelope standard deviation.

        Returns:
            List of float32 kernels.
        """
        if kernel_size % 2 == 0:
            raise ValueError("Gabor kernel_size must be odd.")
        kernels: List[np.ndarray] = []
        for frequency in frequencies:
            if frequency <= 0:
                raise ValueError("Gabor frequency must be positive.")
            wavelength = 1.0 / frequency
            for theta_deg in thetas:
                kernel = cv2.getGaborKernel(
                    (kernel_size, kernel_size),
                    sigma,
                    np.deg2rad(theta_deg),
                    lambd=wavelength,
                    gamma=0.5,
                    psi=0.0,
                    ktype=cv2.CV_32F,
                )
                kernels.append(kernel)
        return kernels

    @property
    def feature_dim(self) -> int:
        """Number of scalar features produced for one superpixel."""
        return 3 + len(self.kernels)

    def _color_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """Convert RGB uint8 into the configured color space.

        Args:
            image_rgb: uint8 RGB image.

        Returns:
            float32 image ``(H, W, 3)``.
        """
        if self.color_space == "hsv":
            converted = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        else:
            converted = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        return converted.astype(np.float32)

    def extract(self, image_rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Pool color and texture descriptors on a superpixel map.

        Args:
            image_rgb: uint8 RGB image.
            labels: Superpixel ids ``(H, W)``.

        Returns:
            float64 array of shape ``(max_label + 1, feature_dim)``. Row ``i``
            describes superpixel ``i``. Empty ids are zeros.
        """
        color_means, _ = region_means(labels, self._color_image(image_rgb))
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        energy_maps = []
        for kernel in self.kernels:
            response = cv2.filter2D(gray, cv2.CV_32F, kernel)
            energy_maps.append(response.astype(np.float32) ** 2)
        energy = np.stack(energy_maps, axis=-1)
        energy_means, _ = region_means(labels, energy)
        features = np.concatenate([color_means, energy_means], axis=1)
        return features
