"""Convert UAVid-style labels, or synthesize a small runnable dataset."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from data.dataloader import IMAGE_SUFFIXES
from src.utils.logger import apply_runtime_paths, load_config, set_seed, setup_logger
from src.utils.visualization import (
    class_index_to_rgb,
    normalize_index_mask,
    rgb_to_class_index,
)

logger = logging.getLogger("uavseg.prepare")

Pair = Tuple[Path, Optional[Path]]


def synthesize_sample(
    rng: np.random.Generator,
    size: int,
    colors: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw one synthetic oblique UAV frame and its class-index mask.

    The layout is intentionally simple (sky band, field, road, blocks, trees)
    so both the SVM and U-Net have a signal to fit when real labels are absent.
    Color noise is added on the RGB image only; the mask stays clean.

    Args:
        rng: NumPy random generator.
        size: Square image side in pixels.
        colors: Project RGB palette.

    Returns:
        Tuple ``(image_rgb uint8, mask uint8)``.
    """
    mask = np.full((size, size), 4, dtype=np.uint8)
    horizon = int(size * 0.34)
    mask[:horizon, :] = 3
    road_top = int(size * 0.62)
    road_height = max(size // 12, 4)
    mask[road_top : road_top + road_height, :] = 1
    mask[road_top + road_height // 2 - 1 : road_top + road_height // 2 + 1, :] = 5

    for _ in range(int(rng.integers(3, 6))):
        width = int(rng.integers(size // 14, size // 5))
        height = int(rng.integers(size // 14, size // 4))
        x_pos = int(rng.integers(0, max(size - width, 1)))
        y_pos = int(rng.integers(horizon // 2, max(road_top - height, horizon // 2 + 1)))
        mask[y_pos : y_pos + height, x_pos : x_pos + width] = 0

    for _ in range(int(rng.integers(4, 8))):
        radius = int(rng.integers(size // 20, size // 10))
        center_x = int(rng.integers(radius, size - radius))
        center_y = int(rng.integers(horizon, size - radius))
        yy, xx = np.ogrid[:size, :size]
        canopy = (yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius ** 2
        mask[canopy] = 2

    image = class_index_to_rgb(mask, colors).astype(np.float32)
    for class_id in range(len(colors)):
        region = mask == class_id
        if not np.any(region):
            continue
        shift = rng.normal(0.0, 6.0, size=(1, 1, 3))
        noise = rng.normal(0.0, 4.0, size=(int(region.sum()), 3))
        image[region] = np.clip(image[region] + shift + noise, 0, 255)
    blurred = cv2.GaussianBlur(image.astype(np.uint8), (3, 3), 0)
    return blurred, mask


def _official_uavid_pairs(raw_dir: Path) -> Dict[str, List[Pair]]:
    """Find UAVid ``Images`` / ``Labels`` pairs under official split folders.

    Args:
        raw_dir: Root that may contain ``uavid_train``, ``uavid_val``, ``uavid_test``.

    Returns:
        Mapping from ``train`` / ``val`` / ``test`` to image and optional label paths.
        Empty when the official layout is absent.
    """
    folder_to_split = {
        "uavid_train": "train",
        "uavid_val": "val",
        "uavid_valid": "val",
        "uavid_validation": "val",
        "uavid_test": "test",
    }
    discovered: Dict[str, List[Pair]] = {}
    if not raw_dir.is_dir():
        return discovered
    for path in raw_dir.rglob("*"):
        if not path.is_dir() or path.name.lower() not in folder_to_split:
            continue
        split = folder_to_split[path.name.lower()]
        for image_path in path.rglob("*"):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if image_path.parent.name.lower() != "images":
                continue
            sequence_dir = image_path.parents[1]
            label_dir = next(
                (child for child in sequence_dir.iterdir() if child.is_dir() and child.name.lower() == "labels"),
                None,
            )
            label_path = None
            if label_dir is not None:
                candidates = list(label_dir.glob(image_path.stem + ".*"))
                label_path = candidates[0] if candidates else None
            discovered.setdefault(split, []).append((image_path, label_path))
    return discovered


def _flat_pairs(raw_dir: Path) -> List[Pair]:
    """Pair ``data/raw/images`` with ``data/raw/masks`` by file stem.

    Args:
        raw_dir: Raw data root.

    Returns:
        List of pairs. Mask may be missing.
    """
    image_dir = raw_dir / "images"
    mask_dir = raw_dir / "masks"
    if not image_dir.is_dir():
        return []
    masks = {}
    if mask_dir.is_dir():
        masks = {path.stem: path for path in mask_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}
    pairs: List[Pair] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        pairs.append((image_path, masks.get(image_path.stem)))
    return pairs


def _assign_splits(
    pairs: Sequence[Pair],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Pair]]:
    """Randomly split a flat pair list into train, val, and test.

    Args:
        pairs: Image/mask pairs.
        train_ratio: Fraction assigned to train.
        val_ratio: Fraction assigned to validation. The rest is test.
        seed: Shuffle seed.

    Returns:
        Split mapping. Small collections still keep at least one training image.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    shuffled = [pairs[int(index)] for index in order]
    count = len(shuffled)
    n_train = max(1, int(round(count * train_ratio)))
    n_val = int(round(count * val_ratio)) if count >= 3 else 0
    if n_train + n_val >= count:
        n_val = max(0, count - n_train - (1 if count - n_train > 1 else 0))
        n_train = count - n_val if count < 3 else max(1, count - n_val - 1)
    n_train = min(n_train, count)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def _read_project_mask(path: Path, config: dict) -> np.ndarray:
    """Load a raw label and convert it to the project class index.

    Args:
        path: Label path.
        config: Experiment configuration.

    Returns:
        int64 mask ``(H, W)``.
    """
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    ignore_index = int(config["classes"]["ignore_index"])
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim == 2:
        return normalize_index_mask(mask, ignore_index=ignore_index)
    if mask.shape[2] == 4:
        mask = mask[:, :, :3]
    rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    return rgb_to_class_index(rgb, config["classes"]["colors"], ignore_index=ignore_index)


def _write_split(split: str, pairs: Sequence[Pair], processed_dir: Path, config: dict) -> int:
    """Resize and store one split.

    Args:
        split: Split name.
        pairs: Source pairs. Entries with no label are skipped.
        processed_dir: Processed root.
        config: Experiment configuration.

    Returns:
        Number of samples written.
    """
    image_dir = processed_dir / split / "images"
    mask_dir = processed_dir / split / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    height = int(config["image"]["height"])
    width = int(config["image"]["width"])
    resize = bool(config.get("prepare", {}).get("resize", True))
    written = 0
    skipped = 0
    for image_path, mask_path in pairs:
        if mask_path is None or not Path(mask_path).is_file():
            skipped += 1
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Cannot read %s", image_path)
            continue
        mask = _read_project_mask(Path(mask_path), config)
        if resize:
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        stem = f"{image_path.parent.parent.name}_{image_path.stem}"
        cv2.imwrite(str(image_dir / f"{stem}.png"), image)
        cv2.imwrite(str(mask_dir / f"{stem}.png"), mask.astype(np.uint8))
        written += 1
    if skipped:
        logger.warning("Split %s skipped %d images that have no label (UAVid test is unlabeled).", split, skipped)
    logger.info("Wrote %d samples to %s", written, split)
    return written


def _clear_processed(processed_dir: Path) -> None:
    """Remove generated split folders but keep the processed root."""
    for split in ("train", "val", "test"):
        target = processed_dir / split
        if target.exists():
            shutil.rmtree(target)


def _processed_has_data(processed_dir: Path) -> bool:
    """Return whether any processed training image already exists."""
    image_dir = processed_dir / "train" / "images"
    if not image_dir.is_dir():
        return False
    return any(path.suffix.lower() in IMAGE_SUFFIXES for path in image_dir.iterdir())


def generate_synthetic(config: dict, processed_dir: Path) -> None:
    """Write the small synthetic train/val/test set described in the config.

    Args:
        config: Experiment configuration.
        processed_dir: Output root.
    """
    spec = config["prepare"]["synthetic"]
    size = int(spec.get("image_size", config["image"]["height"]))
    counts = {"train": int(spec["train"]), "val": int(spec["val"]), "test": int(spec["test"])}
    rng = np.random.default_rng(int(config["project"]["seed"]))
    colors = config["classes"]["colors"]
    for split, count in counts.items():
        image_dir = processed_dir / split / "images"
        mask_dir = processed_dir / split / "masks"
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image, mask = synthesize_sample(rng, size, colors)
            stem = f"synthetic_{index:04d}"
            cv2.imwrite(str(image_dir / f"{stem}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mask_dir / f"{stem}.png"), mask)
        logger.info("Synthetic %-5s | %d images of size %d", split, count, size)


def run(config_path: str, synthetic: bool = False, force: bool = False) -> None:
    """Prepare ``data/processed`` from raw UAV labels or synthetic shapes.

    Args:
        config_path: Path to ``config.yaml``.
        synthetic: Generate the built-in synthetic set even if raw images exist.
        force: Replace an existing processed training split.
    """
    config = apply_runtime_paths(load_config(config_path))
    setup_logger("uavseg", config["paths"]["log_dir"])
    set_seed(int(config["project"]["seed"]))
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    if _processed_has_data(processed_dir) and not force:
        logger.info(
            "Processed training images already exist in %s. Pass --force to rebuild.",
            processed_dir,
        )
        return

    if force:
        _clear_processed(processed_dir)

    official = {} if synthetic else _official_uavid_pairs(raw_dir)
    flat = [] if synthetic or official else _flat_pairs(raw_dir)
    if synthetic or (not official and not flat):
        if not synthetic:
            logger.warning(
                "No UAVid folders or data/raw/images were found. "
                "Generating a synthetic dataset so the pipeline can be checked. "
                "Replace it with UAVid before reporting course metrics."
            )
        else:
            logger.info("Generating the synthetic dataset.")
        generate_synthetic(config, processed_dir)
        return

    if official:
        logger.info(
            "Found UAVid layout: train=%d val=%d test=%d",
            len(official.get("train", [])),
            len(official.get("val", [])),
            len(official.get("test", [])),
        )
        for split, pairs in official.items():
            _write_split(split, pairs, processed_dir, config)
        return

    logger.info("Found %d flat image/mask pairs. Splitting them.", len(flat))
    prepare_cfg = config.get("prepare", {})
    splits = _assign_splits(
        flat,
        train_ratio=float(prepare_cfg.get("train_ratio", 0.7)),
        val_ratio=float(prepare_cfg.get("val_ratio", 0.15)),
        seed=int(config["project"]["seed"]),
    )
    for split, pairs in splits.items():
        _write_split(split, pairs, processed_dir, config)


if __name__ == "__main__":
    run("config/config.yaml", synthetic=True, force=True)
