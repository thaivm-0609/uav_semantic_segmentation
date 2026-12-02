"""Confusion-matrix metrics for semantic segmentation.

Pixel accuracy and IoU follow the definitions used in the project brief:

    Pixel Accuracy = sum_i TP_i / total_pixels
    IoU_c = TP_c / (TP_c + FP_c + FN_c)
    mIoU = mean of IoU_c over classes whose denominator is positive

Classes that never appear in the ground truth and are never predicted are
excluded from mIoU (their denominator is zero). A class that is absent from
the ground truth but predicted still has IoU 0 and is included.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def confusion_matrix(
    prediction: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
) -> np.ndarray:
    """Accumulate a confusion matrix from a prediction and a ground-truth mask.

    Rows are ground-truth classes and columns are predicted classes.

    Args:
        prediction: Integer prediction of any shape broadcastable with ``target``.
        target: Integer ground truth of the same shape.
        num_classes: Number of valid classes, ids ``0 .. num_classes - 1``.
        ignore_index: Ground-truth id excluded from the matrix.

    Returns:
        int64 matrix of shape ``(num_classes, num_classes)``.
    """
    pred = np.asarray(prediction).reshape(-1).astype(np.int64)
    gt = np.asarray(target).reshape(-1).astype(np.int64)
    if pred.shape != gt.shape:
        raise ValueError(f"Prediction and target shapes differ: {pred.shape} vs {gt.shape}")

    valid = (gt != ignore_index) & (gt >= 0) & (gt < num_classes)
    valid &= (pred >= 0) & (pred < num_classes)
    gt = gt[valid]
    pred = pred[valid]
    indices = num_classes * gt + pred
    counts = np.bincount(indices, minlength=num_classes ** 2)
    return counts.reshape(num_classes, num_classes).astype(np.int64)


def scores_from_confusion(
    matrix: np.ndarray,
    class_names: Sequence[str] | None = None,
) -> Dict[str, object]:
    """Compute pixel accuracy, per-class IoU, and mean IoU.

    Args:
        matrix: Confusion matrix ``(C, C)`` from :func:`confusion_matrix`.
        class_names: Optional names used to build ``iou_by_name``.

    Returns:
        Dictionary with ``pixel_accuracy``, ``iou_per_class`` (list, NaN when
        the class denominator is zero), ``miou``, and ``support``.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    true_positive = np.diag(matrix)
    false_positive = matrix.sum(axis=0) - true_positive
    false_negative = matrix.sum(axis=1) - true_positive
    denominator = true_positive + false_positive + false_negative
    iou = np.full(matrix.shape[0], np.nan, dtype=np.float64)
    present = denominator > 0
    iou[present] = true_positive[present] / denominator[present]
    total = float(matrix.sum())
    pixel_accuracy = float(true_positive.sum() / total) if total > 0 else 0.0
    mean_iou = float(np.nanmean(iou)) if np.any(present) else 0.0
    names = list(class_names) if class_names is not None else [str(i) for i in range(matrix.shape[0])]
    return {
        "pixel_accuracy": pixel_accuracy,
        "iou_per_class": [float(value) for value in iou],
        "iou_by_name": {name: float(value) for name, value in zip(names, iou)},
        "miou": mean_iou,
        "support": [int(value) for value in matrix.sum(axis=1)],
    }


def format_score_line(method: str, scores: Dict[str, object]) -> str:
    """Format one method as a single log line.

    Args:
        method: Display name.
        scores: Output of :func:`scores_from_confusion`.

    Returns:
        Human-readable summary.
    """
    return (
        f"{method}: pixel_acc={float(scores['pixel_accuracy']):.4f} "
        f"mIoU={float(scores['miou']):.4f}"
    )
