"""Palette conversion and report figures for segmentation masks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("uavseg.visualization")

# Official UAVid / UAVid++ RGB colors that are not identical to this project's
# six-class palette. Values are mapped into the course taxonomy.
# Building, Road, Tree, Low vegetation, and Clutter already match `classes.colors`.
UAVID_EXTRA_RGB_TO_CLASS: Dict[Tuple[int, int, int], int] = {
    (64, 0, 128): 5,       # Dynamic car -> Clutter
    (192, 0, 192): 5,      # Static car -> Clutter
    (64, 64, 0): 5,        # Human -> Clutter
    (0, 0, 255): 5,        # Water (UAVid++) -> Clutter
    (70, 70, 70): 0,       # Roof (UAVid++) -> Building
    (128, 255, 255): 3,    # Sky (UAVid++) -> Sky
}

# UAVid trainId order from the public toolkit:
# 0 clutter, 1 building, 2 road, 3 tree, 4 low vegetation,
# 5 moving car, 6 static car, 7 human.
UAVID_TRAIN_ID_TO_CLASS: Tuple[int, ...] = (5, 0, 1, 2, 4, 5, 5, 5)


def class_index_to_rgb(
    mask: np.ndarray,
    colors: Sequence[Sequence[int]],
    ignore_index: int = 255,
) -> np.ndarray:
    """Paint a class-index mask with the project RGB palette.

    Args:
        mask: Integer mask of shape ``(H, W)``.
        colors: RGB triples, one per class id.
        ignore_index: Pixels with this id are drawn black.

    Returns:
        uint8 RGB image of shape ``(H, W, 3)``.
    """
    rgb = np.zeros((*mask.shape[:2], 3), dtype=np.uint8)
    for class_id, color in enumerate(colors):
        rgb[mask == class_id] = np.array(color, dtype=np.uint8)
    rgb[mask == ignore_index] = 0
    return rgb


def rgb_to_class_index(
    mask_rgb: np.ndarray,
    colors: Sequence[Sequence[int]],
    ignore_index: int = 255,
    extra_color_map: Optional[Dict[Tuple[int, int, int], int]] = None,
) -> np.ndarray:
    """Convert an RGB label image into a class-index mask.

    Project palette colors are applied first. Remaining pixels are matched
    against ``extra_color_map`` (UAVid vehicle / human colors by default).

    Args:
        mask_rgb: uint8 RGB label of shape ``(H, W, 3)``.
        colors: Project palette, index-aligned with class ids.
        ignore_index: Value written for colors that match nothing.
        extra_color_map: Optional RGB-to-class overrides.

    Returns:
        int64 mask of shape ``(H, W)``.
    """
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] < 3:
        raise ValueError(f"Expected an RGB mask, got shape {mask_rgb.shape}")
    rgb = mask_rgb[:, :, :3]
    index = np.full(rgb.shape[:2], ignore_index, dtype=np.int64)
    for class_id, color in enumerate(colors):
        match = np.all(rgb == np.asarray(color, dtype=np.uint8), axis=-1)
        index[match] = class_id

    mapping = UAVID_EXTRA_RGB_TO_CLASS if extra_color_map is None else extra_color_map
    unmatched = index == ignore_index
    if unmatched.any():
        for color, class_id in mapping.items():
            match = unmatched & np.all(rgb == np.asarray(color, dtype=np.uint8), axis=-1)
            index[match] = class_id
            unmatched = index == ignore_index
    return index


def normalize_index_mask(mask: np.ndarray, ignore_index: int = 255) -> np.ndarray:
    """Map a single-channel label to this project's class ids.

    Masks whose values already lie in ``{0..5, ignore_index}`` are returned
    unchanged. Masks whose maximum value is at most 7 are treated as UAVid
    trainIds and remapped.

    Args:
        mask: Integer mask of shape ``(H, W)``.
        ignore_index: Label ignored by the loss and the metrics.

    Returns:
        int64 class-index mask.

    Raises:
        ValueError: If the id set matches neither convention.
    """
    label = mask.astype(np.int64)
    unique = np.unique(label)
    project_ids = set(range(6)) | {ignore_index}
    if set(unique.tolist()).issubset(project_ids):
        return label
    if int(unique.max()) <= 7 and int(unique.min()) >= 0:
        lookup = np.full(8, ignore_index, dtype=np.int64)
        for source_id, target_id in enumerate(UAVID_TRAIN_ID_TO_CLASS):
            lookup[source_id] = target_id
        converted = np.full(label.shape, ignore_index, dtype=np.int64)
        valid = (label >= 0) & (label <= 7)
        converted[valid] = lookup[label[valid]]
        logger.info("Remapped a single-channel mask from UAVid trainId to the 6-class taxonomy.")
        return converted
    raise ValueError(
        "Unrecognized mask ids. Use RGB UAVid labels, UAVid trainId 0..7, "
        f"or project ids 0..5. Found values {unique[:12].tolist()}."
    )


def denormalize_image(
    image: np.ndarray,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Invert ImageNet normalization and return a uint8 RGB image.

    Args:
        image: Float image ``(3, H, W)`` or ``(H, W, 3)``.
        mean: Per-channel mean used in the transform.
        std: Per-channel standard deviation used in the transform.

    Returns:
        uint8 RGB image of shape ``(H, W, 3)``.
    """
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    restored = array * std_arr + mean_arr
    return np.clip(restored * 255.0, 0, 255).astype(np.uint8)


def save_comparison_figure(
    image_rgb: np.ndarray,
    ground_truth: Optional[np.ndarray],
    prediction: np.ndarray,
    colors: Sequence[Sequence[int]],
    class_names: Sequence[str],
    output_path: str,
    title: str = "UAV semantic segmentation",
    alpha: float = 0.5,
) -> None:
    """Save a panel with the original image, ground truth, and prediction.

    Args:
        image_rgb: uint8 RGB image.
        ground_truth: Class-index mask, or ``None`` when labels are unavailable.
        prediction: Class-index mask aligned with ``image_rgb``.
        colors: RGB palette.
        class_names: Legend labels aligned with ``colors``.
        output_path: Destination PNG path.
        title: Figure title.
        alpha: Opacity of the predicted overlay drawn under the raw image panel.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    color_pred = class_index_to_rgb(prediction, colors)
    blended = (
        image_rgb.astype(np.float32) * (1.0 - alpha) + color_pred.astype(np.float32) * alpha
    ).astype(np.uint8)

    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    panels = [
        (image_rgb, "Image"),
        (blended, "Overlay"),
        (
            class_index_to_rgb(ground_truth, colors) if ground_truth is not None else np.zeros_like(image_rgb),
            "Ground truth" if ground_truth is not None else "Ground truth (n/a)",
        ),
        (color_pred, "Prediction"),
    ]
    for axis, (panel, panel_title) in zip(axes, panels):
        axis.imshow(panel)
        axis.set_title(panel_title)
        axis.axis("off")

    handles = [
        Patch(facecolor=np.asarray(color, dtype=np.float32) / 255.0, edgecolor="black", label=name)
        for name, color in zip(class_names, colors)
    ]
    figure.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    logger.info("Saved comparison figure to %s", destination)


def _blend_overlay(
    image_rgb: np.ndarray,
    prediction: np.ndarray,
    colors: Sequence[Sequence[int]],
    alpha: float,
) -> np.ndarray:
    """Return an RGB overlay of ``prediction`` on ``image_rgb``."""
    color_pred = class_index_to_rgb(prediction, colors)
    blended = image_rgb.astype(np.float32) * (1.0 - alpha) + color_pred.astype(np.float32) * alpha
    return blended.astype(np.uint8)


def save_methods_comparison_figure(
    image_rgb: np.ndarray,
    svm_prediction: Optional[np.ndarray],
    deep_prediction: Optional[np.ndarray],
    colors: Sequence[Sequence[int]],
    class_names: Sequence[str],
    output_path: str,
    title: str = "Demo phân vùng ngữ nghĩa UAV",
    alpha: float = 0.5,
) -> None:
    """Save one row with the original image and SVM / deep-learning overlays.

    Missing predictions are shown as a blank panel labeled ``n/a``.

    Args:
        image_rgb: uint8 RGB image.
        svm_prediction: SVM class-index mask, or ``None``.
        deep_prediction: Network class-index mask, or ``None``.
        colors: RGB palette.
        class_names: Legend labels aligned with ``colors``.
        output_path: Destination PNG path.
        title: Figure title.
        alpha: Overlay opacity for SVM and deep-learning panels.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    placeholder = np.zeros_like(image_rgb)
    panels = [
        (image_rgb, "Ảnh gốc"),
        (
            _blend_overlay(image_rgb, svm_prediction, colors, alpha)
            if svm_prediction is not None
            else placeholder,
            "Superpixel + SVM" if svm_prediction is not None else "SVM (chưa có checkpoint)",
        ),
        (
            _blend_overlay(image_rgb, deep_prediction, colors, alpha)
            if deep_prediction is not None
            else placeholder,
            "Deep learning (U-Net)" if deep_prediction is not None else "Deep (chưa có checkpoint)",
        ),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for axis, (panel, panel_title) in zip(axes, panels):
        axis.imshow(panel)
        axis.set_title(panel_title)
        axis.axis("off")

    handles = [
        Patch(facecolor=np.asarray(color, dtype=np.float32) / 255.0, edgecolor="black", label=name)
        for name, color in zip(class_names, colors)
    ]
    figure.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.08, 1, 0.93))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    logger.info("Saved methods comparison figure to %s", destination)


def save_iou_chart(
    class_names: Sequence[str],
    series: Dict[str, Sequence[float]],
    output_path: str,
) -> None:
    """Save a grouped bar chart of per-class IoU.

    Args:
        class_names: Labels on the x-axis.
        series: Mapping from method name to per-class IoU values.
        output_path: Destination PNG path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(class_names)
    methods = list(series.keys())
    x_pos = np.arange(len(names), dtype=np.float32)
    width = 0.8 / max(len(methods), 1)
    figure, axis = plt.subplots(figsize=(10, 4.5))
    for offset, method in enumerate(methods):
        values = np.asarray(series[method], dtype=np.float32)
        axis.bar(x_pos + offset * width, values, width=width, label=method)
    axis.set_xticks(x_pos + width * max(len(methods) - 1, 0) / 2.0)
    axis.set_xticklabels(names, rotation=20, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("IoU")
    axis.set_title("Per-class IoU")
    axis.legend()
    axis.grid(axis="y", linestyle="--", alpha=0.4)
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def save_training_history(history: Dict[str, List[float]], output_path: str) -> None:
    """Plot training loss and validation mIoU.

    Args:
        history: Dict with ``train_loss`` and ``val_miou`` lists.
        output_path: Destination PNG path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis_loss = plt.subplots(figsize=(8, 4))
    epochs = np.arange(1, len(history.get("train_loss", [])) + 1)
    if len(epochs):
        axis_loss.plot(epochs, history["train_loss"], label="Train loss", color="tab:blue")
    axis_loss.set_xlabel("Epoch")
    axis_loss.set_ylabel("Loss")
    axis_iou = axis_loss.twinx()
    if history.get("val_miou"):
        axis_iou.plot(epochs, history["val_miou"], label="Val mIoU", color="tab:orange")
    axis_iou.set_ylabel("mIoU")
    axis_iou.set_ylim(0.0, 1.0)
    lines = axis_loss.get_lines() + axis_iou.get_lines()
    axis_loss.legend(lines, [line.get_label() for line in lines], loc="best")
    axis_loss.set_title("U-Net training")
    axis_loss.grid(linestyle="--", alpha=0.4)
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def save_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    output_path: str,
    title: str,
) -> None:
    """Save a row-normalized confusion matrix figure.

    Args:
        matrix: Integer matrix of shape ``(C, C)`` with true class on rows.
        class_names: Tick labels.
        output_path: Destination PNG path.
        title: Figure title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    totals = matrix.sum(axis=1, keepdims=True).astype(np.float64)
    normalized = np.divide(matrix, np.maximum(totals, 1.0))
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(normalized, vmin=0.0, vmax=1.0, cmap="Blues")
    axis.set_xticks(np.arange(len(class_names)))
    axis.set_yticks(np.arange(len(class_names)))
    axis.set_xticklabels(class_names, rotation=30, ha="right")
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
