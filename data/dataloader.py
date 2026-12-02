"""PyTorch dataset for paired UAV images and semantic masks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.preprocessing.transforms import build_transforms, numpy_to_tensors
from src.utils.visualization import normalize_index_mask, rgb_to_class_index

logger = logging.getLogger("uavseg.data")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def read_image_rgb(path: Path) -> np.ndarray:
    """Read an image file as uint8 RGB.

    Args:
        path: Image path.

    Returns:
        Array of shape ``(H, W, 3)``.

    Raises:
        FileNotFoundError: If OpenCV cannot decode the file.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(path: Path, config: Dict[str, Any]) -> np.ndarray:
    """Read a label file as a project class-index mask.

    RGB labels are matched to the project palette and the UAVid extra colors.
    Single-channel labels are kept when they already use ids 0..5, otherwise
    UAVid trainIds 0..7 are remapped.

    Args:
        path: Mask path.
        config: Experiment configuration providing the palette and ignore id.

    Returns:
        int64 mask of shape ``(H, W)``.
    """
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    ignore_index = int(config["classes"]["ignore_index"])
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim == 2:
        return normalize_index_mask(mask, ignore_index=ignore_index)
    if mask.shape[2] == 4:
        mask = mask[:, :, :3]
    rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    return rgb_to_class_index(rgb, config["classes"]["colors"], ignore_index=ignore_index)


def _list_pairs(split_dir: Path) -> List[Tuple[Path, Path]]:
    """Pair ``images`` and ``masks`` files that share a stem.

    Args:
        split_dir: Directory containing ``images`` and ``masks`` folders.

    Returns:
        Sorted list of ``(image, mask)`` paths. Images without a mask are skipped.
    """
    image_dir = split_dir / "images"
    mask_dir = split_dir / "masks"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        return []
    masks_by_stem = {path.stem: path for path in mask_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}
    pairs: List[Tuple[Path, Path]] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        mask_path = masks_by_stem.get(image_path.stem)
        if mask_path is None:
            logger.warning("Skip %s because no mask shares its file stem.", image_path.name)
            continue
        pairs.append((image_path, mask_path))
    return pairs


class UAVDataset(Dataset):
    """Paired UAV image / mask dataset.

    Processed data is stored as::

        processed/{train,val,test}/images/<stem>.png
        processed/{train,val,test}/masks/<stem>.png

    ``__getitem__`` returns a float image tensor ``(3, H, W)`` and a long
    mask tensor ``(H, W)``.
    """

    def __init__(
        self,
        processed_dir: str,
        split: str,
        config: Dict[str, Any],
        augment: bool = False,
        transform: Optional[Callable[..., Dict[str, np.ndarray]]] = None,
    ) -> None:
        """Index one split.

        Args:
            processed_dir: Root that contains the split folders.
            split: ``train``, ``val``, or ``test``.
            config: Experiment configuration.
            augment: Enable the training augmentation pipeline.
            transform: Optional Albumentations callable. When omitted, one is
                built from ``config``.

        Raises:
            FileNotFoundError: If the split directory has no image/mask pairs.
        """
        self.split = split
        self.config = config
        self.samples = _list_pairs(Path(processed_dir) / split)
        if not self.samples:
            raise FileNotFoundError(
                f"No image/mask pairs in {Path(processed_dir) / split}. "
                "Run `python main.py --mode prepare_data --synthetic` or place UAVid under data/raw."
            )
        self.transform = transform if transform is not None else build_transforms(config, train=augment)
        logger.info("Split %-5s | %d pairs | augment=%s", split, len(self.samples), augment)

    def __len__(self) -> int:
        """Return the number of labeled images."""
        return len(self.samples)

    def read_numpy(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Load the original uint8 RGB image and the class-index mask.

        Args:
            index: Sample index.

        Returns:
            Tuple ``(image_rgb, mask)``.
        """
        image_path, mask_path = self.samples[index]
        return read_image_rgb(image_path), read_mask(mask_path, self.config)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load, augment, and tensorize one sample.

        Args:
            index: Sample index.

        Returns:
            Image float tensor and mask long tensor.
        """
        image, mask = self.read_numpy(index)
        transformed = self.transform(image=image, mask=mask)
        return numpy_to_tensors(transformed["image"], transformed["mask"])


def create_dataloaders(
    config: Dict[str, Any],
    splits: Sequence[str] = ("train", "val", "test"),
    augment_train: bool = True,
) -> Dict[str, DataLoader]:
    """Build a dataloader for every available split.

    Missing splits are omitted instead of raising, so evaluation can run
    when a dataset only has a validation set. An empty directory still
    raises inside :class:`UAVDataset` only when that split was requested
    and the folder exists but contains no pairs. A missing folder is skipped.

    Args:
        config: Experiment configuration with absolute ``paths.processed_dir``.
        splits: Split names to try.
        augment_train: Augment the training split.

    Returns:
        Mapping from split name to dataloader.
    """
    processed = Path(config["paths"]["processed_dir"])
    spec = config["deep_learning"]
    batch_size = int(spec.get("batch_size", 4))
    eval_batch = int(config.get("evaluation", {}).get("batch_size", batch_size))
    num_workers = int(spec.get("num_workers", 0))
    pin_memory = torch.cuda.is_available()
    loaders: Dict[str, DataLoader] = {}
    for split in splits:
        split_dir = processed / split
        if not split_dir.is_dir():
            logger.warning("Split directory does not exist, skipping: %s", split_dir)
            continue
        dataset = UAVDataset(
            processed_dir=str(processed),
            split=split,
            config=config,
            augment=augment_train and split == "train",
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size if split == "train" else eval_batch,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
    return loaders
