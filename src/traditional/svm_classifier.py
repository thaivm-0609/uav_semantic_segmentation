"""Train and apply an RBF SVM on superpixel descriptors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing.superpixel import segment_superpixels
from src.traditional.feature_extractor import SuperpixelFeatureExtractor

logger = logging.getLogger("uavseg.svm")


def majority_labels(
    superpixels: np.ndarray,
    ground_truth: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
) -> np.ndarray:
    """Assign each superpixel the majority ground-truth class of its pixels.

    Args:
        superpixels: Superpixel id map ``(H, W)``.
        ground_truth: Class-index mask ``(H, W)``.
        num_classes: Number of valid class ids, starting at 0.
        ignore_index: Pixels with this id do not vote.

    Returns:
        int64 array of shape ``(max_id + 1,)``. Regions with no valid pixel
        are set to ``ignore_index``.
    """
    region_count = int(superpixels.max()) + 1
    votes = np.zeros((region_count, num_classes), dtype=np.int64)
    valid = (ground_truth != ignore_index) & (ground_truth >= 0) & (ground_truth < num_classes)
    np.add.at(votes, (superpixels[valid], ground_truth[valid]), 1)
    majority = votes.argmax(axis=1).astype(np.int64)
    empty = votes.sum(axis=1) == 0
    majority[empty] = ignore_index
    return majority


class SuperpixelSVM:
    """RBF-kernel SVM that labels superpixels and paints a dense mask.

    Features are standardized with ``StandardScaler`` before the SVM, because
    Lab/HSV means and Gabor energies live on different scales.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Create an unfitted classifier from the experiment config.

        Args:
            config: Full experiment configuration.
        """
        self.config = config
        svm_cfg = config["svm"]
        gamma = svm_cfg.get("gamma", "scale")
        if isinstance(gamma, str) and gamma not in {"scale", "auto"}:
            gamma = float(gamma)
        self.model = SVC(
            kernel=str(svm_cfg.get("kernel", "rbf")),
            C=float(svm_cfg.get("C", 1.0)),
            gamma=gamma,
            class_weight="balanced",
            max_iter=int(svm_cfg.get("max_iter", 5000)),
        )
        self.scaler = StandardScaler()
        self.extractor = SuperpixelFeatureExtractor(config)
        self.train_snapshot = {
            "superpixel": config["superpixel"],
            "features": config["features"],
            "image": config["image"],
            "classes": config["classes"],
        }
        self._fitted = False

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SuperpixelSVM":
        """Fit the scaler and the SVM.

        Args:
            features: Array ``(N, D)`` of superpixel descriptors.
            labels: Integer class ids ``(N,)``. ``ignore_index`` rows must
                already have been removed.

        Returns:
            This instance.

        Raises:
            ValueError: If fewer than two classes are present.
        """
        if features.ndim != 2:
            raise ValueError(f"Features must have shape (N, D), got {features.shape}")
        if len(features) != len(labels):
            raise ValueError("Feature and label counts do not match.")
        unique = np.unique(labels)
        if unique.size < 2:
            raise ValueError(
                "SVM training needs at least two classes. "
                f"Only found {unique.tolist()}."
            )
        scaled = self.scaler.fit_transform(features)
        logger.info(
            "Fitting SVM on %d superpixels, %d features, classes=%s",
            len(features),
            features.shape[1],
            unique.tolist(),
        )
        self.model.fit(scaled, labels)
        self._fitted = True
        return self

    def predict_regions(self, features: np.ndarray) -> np.ndarray:
        """Predict a class id for every superpixel row.

        Args:
            features: Array ``(R, D)`` aligned with superpixel ids ``0..R-1``.

        Returns:
            int64 predictions of shape ``(R,)``.
        """
        if not self._fitted:
            raise RuntimeError("SVM is not fitted.")
        scaled = self.scaler.transform(features)
        return self.model.predict(scaled).astype(np.int64)

    def labels_to_mask(self, superpixels: np.ndarray, region_classes: np.ndarray) -> np.ndarray:
        """Paint region classes back onto the pixel grid.

        Args:
            superpixels: Superpixel id map.
            region_classes: Class of each superpixel id.

        Returns:
            int64 mask of shape ``(H, W)``.
        """
        return region_classes[superpixels.astype(np.int64)].astype(np.int64)

    def predict_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """Segment one RGB image at the configured resolution, then upsample.

        Superpixels and features are computed on the training resolution so
        inference matches the SVM training distribution. The mask is resized
        back to the original size with nearest-neighbor interpolation.

        Args:
            image_rgb: uint8 RGB image of any spatial size.

        Returns:
            int64 class-index mask at the original resolution.
        """
        if not self._fitted:
            raise RuntimeError("SVM is not fitted.")
        height = int(self.train_snapshot["image"]["height"])
        width = int(self.train_snapshot["image"]["width"])
        resized = cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        mini_config = {
            "superpixel": self.train_snapshot["superpixel"],
            "features": self.train_snapshot["features"],
            "image": self.train_snapshot["image"],
            "classes": self.train_snapshot["classes"],
        }
        superpixels = segment_superpixels(resized, mini_config)
        features = self.extractor.extract(resized, superpixels)
        region_classes = self.predict_regions(features)
        small_mask = self.labels_to_mask(superpixels, region_classes)
        full_mask = cv2.resize(
            small_mask.astype(np.uint8),
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        return full_mask.astype(np.int64)

    def save(self, path: str) -> None:
        """Serialize the scaler, SVM, and the feature settings used to train it.

        Args:
            path: Destination ``.joblib`` path.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "train_snapshot": self.train_snapshot,
                "fitted": self._fitted,
            },
            destination,
        )
        logger.info("Saved SVM checkpoint to %s", destination)

    @classmethod
    def load(cls, path: str, config: Optional[Dict[str, Any]] = None) -> "SuperpixelSVM":
        """Load a classifier produced by :meth:`save`.

        Args:
            path: ``.joblib`` checkpoint.
            config: Current experiment config. Feature extraction uses the
                snapshot stored in the checkpoint so a later YAML edit cannot
                silently change the descriptor.

        Returns:
            Fitted ``SuperpixelSVM``.
        """
        payload = joblib.load(path)
        snapshot = payload["train_snapshot"]
        merged = dict(config or {})
        merged.update(snapshot)
        # `svm` hyperparameters are only needed to construct the placeholder.
        if "svm" not in merged:
            merged["svm"] = {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "max_iter": 5000,
            }
        instance = cls(merged)
        instance.model = payload["model"]
        instance.scaler = payload["scaler"]
        instance.train_snapshot = snapshot
        instance.extractor = SuperpixelFeatureExtractor(merged)
        instance._fitted = bool(payload.get("fitted", True))
        logger.info("Loaded SVM checkpoint from %s", path)
        return instance


def subsample_rows(
    features: np.ndarray,
    labels: np.ndarray,
    max_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly thin a superpixel table down to ``max_samples`` rows.

    Args:
        features: Array ``(N, D)``.
        labels: Array ``(N,)``.
        max_samples: Maximum rows to keep. Non-positive keeps every row.
        seed: NumPy seed for the subsample.

    Returns:
        Tuple of subsampled features and labels. Class coverage is preserved
        when every class has at least one row and ``max_samples`` is large
        enough: one row per class is kept before the random fill.
    """
    if max_samples <= 0 or len(features) <= max_samples:
        return features, labels
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    chosen: list[int] = []
    if len(classes) >= max_samples:
        picked_classes = rng.choice(classes, size=max_samples, replace=False)
        for class_id in np.atleast_1d(picked_classes):
            candidates = np.flatnonzero(labels == class_id)
            chosen.append(int(rng.choice(candidates)))
        selected = np.asarray(chosen, dtype=np.int64)
        return features[selected], labels[selected]

    for class_id in classes:
        candidates = np.flatnonzero(labels == class_id)
        chosen.append(int(rng.choice(candidates)))
    remaining_slots = max_samples - len(chosen)
    pool = np.setdiff1d(np.arange(len(labels)), np.asarray(chosen, dtype=np.int64), assume_unique=False)
    if remaining_slots > 0 and len(pool):
        extra = rng.choice(pool, size=min(remaining_slots, len(pool)), replace=False)
        chosen.extend(int(index) for index in np.atleast_1d(extra))
    selected = np.asarray(chosen, dtype=np.int64)
    return features[selected], labels[selected]
