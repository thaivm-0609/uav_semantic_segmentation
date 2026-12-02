"""Tests for tensor shapes produced by UAVDataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("albumentations")
torch = pytest.importorskip("torch")

from data.dataloader import UAVDataset, create_dataloaders


def _config(processed: Path) -> dict:
    """Minimal experiment dictionary for a 32x32 dataset."""
    return {
        "classes": {
            "num_classes": 6,
            "ignore_index": 255,
            "names": ["Building", "Road", "Vegetation", "Sky", "Land", "Clutter"],
            "colors": [
                [128, 0, 0],
                [128, 64, 128],
                [0, 128, 0],
                [128, 255, 255],
                [128, 128, 0],
                [0, 0, 0],
            ],
        },
        "image": {
            "height": 32,
            "width": 32,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "augmentation": {
            "horizontal_flip_p": 1.0,
            "vertical_flip_p": 0.0,
            "color_jitter": {"brightness": 0.1, "contrast": 0.1, "saturation": 0.1, "hue": 0.02},
            "random_crop_scale": [0.8, 1.0],
        },
        "deep_learning": {"batch_size": 2, "num_workers": 0},
        "evaluation": {},
        "paths": {"processed_dir": str(processed)},
        "project": {"seed": 42},
    }


def _write_split(root: Path, split: str, count: int) -> None:
    """Write ``count`` random RGB images and index masks."""
    image_dir = root / split / "images"
    mask_dir = root / split / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for index in range(count):
        image = rng.integers(0, 255, size=(48, 40, 3), dtype=np.uint8)
        mask = rng.integers(0, 6, size=(48, 40), dtype=np.uint8)
        cv2.imwrite(str(image_dir / f"sample_{index:02d}.png"), image)
        cv2.imwrite(str(mask_dir / f"sample_{index:02d}.png"), mask)


def test_dataset_tensor_shapes(tmp_path: Path) -> None:
    """A sample is a float CHW image and a long HW mask at the config size."""
    _write_split(tmp_path, "train", 2)
    dataset = UAVDataset(str(tmp_path), "train", _config(tmp_path), augment=True)
    image, mask = dataset[0]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert mask.shape == (32, 32)
    assert mask.dtype == torch.long
    assert int(mask.min()) >= 0
    assert int(mask.max()) <= 5


def test_dataloader_batch(tmp_path: Path) -> None:
    """The training loader stacks a batch of two samples."""
    _write_split(tmp_path, "train", 2)
    loaders = create_dataloaders(_config(tmp_path), splits=("train",), augment_train=False)
    images, masks = next(iter(loaders["train"]))
    assert images.shape == (2, 3, 32, 32)
    assert masks.shape == (2, 32, 32)
