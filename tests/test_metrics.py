"""Tests for confusion-matrix metrics and the color palette."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import confusion_matrix, scores_from_confusion
from src.utils.visualization import class_index_to_rgb, normalize_index_mask, rgb_to_class_index

COLORS = [
    [128, 0, 0],
    [128, 64, 128],
    [0, 128, 0],
    [128, 255, 255],
    [128, 128, 0],
    [0, 0, 0],
]


def test_pixel_accuracy_and_iou_match_the_definitions() -> None:
    """Check TP / FP / FN on a two-class mask with a known confusion matrix."""
    prediction = np.array([[0, 0], [1, 1]])
    target = np.array([[0, 0], [1, 0]])
    matrix = confusion_matrix(prediction, target, num_classes=2, ignore_index=255)
    scores = scores_from_confusion(matrix, class_names=["a", "b"])

    assert matrix.tolist() == [[2, 1], [0, 1]]
    assert scores["pixel_accuracy"] == 0.75
    assert np.isclose(scores["iou_per_class"][0], 2.0 / 3.0)
    assert np.isclose(scores["iou_per_class"][1], 0.5)
    assert np.isclose(scores["miou"], (2.0 / 3.0 + 0.5) / 2.0)


def test_perfect_prediction_has_unit_iou() -> None:
    """A mask that matches the ground truth has IoU 1 on classes that appear."""
    target = np.array([[0, 1], [1, 0]])
    matrix = confusion_matrix(target, target, num_classes=2)
    scores = scores_from_confusion(matrix)
    assert scores["pixel_accuracy"] == 1.0
    assert np.allclose(scores["iou_per_class"], [1.0, 1.0])
    assert scores["miou"] == 1.0


def test_ignore_index_is_excluded() -> None:
    """Pixels labeled 255 do not contribute true positives or errors."""
    target = np.array([0, 255])
    prediction = np.array([0, 1])
    matrix = confusion_matrix(prediction, target, num_classes=2, ignore_index=255)
    scores = scores_from_confusion(matrix)
    assert matrix.sum() == 1
    assert scores["pixel_accuracy"] == 1.0
    assert np.isnan(scores["iou_per_class"][1])
    assert scores["miou"] == 1.0


def test_rgb_palette_roundtrip_and_uavid_car_mapping() -> None:
    """Project colors survive a round trip, and a UAVid car color becomes Clutter."""
    mask = np.array([[0, 1], [4, 5]], dtype=np.int64)
    painted = class_index_to_rgb(mask, COLORS)
    recovered = rgb_to_class_index(painted, COLORS)
    assert np.array_equal(recovered, mask)

    car = np.zeros((1, 1, 3), dtype=np.uint8)
    car[0, 0] = (64, 0, 128)
    assert rgb_to_class_index(car, COLORS)[0, 0] == 5


def test_uavid_train_id_remap() -> None:
    """UAVid trainId 1 is Building and trainId 2 is Road in this taxonomy."""
    source = np.array([[1, 2], [7, 0]], dtype=np.uint8)
    converted = normalize_index_mask(source)
    assert converted.tolist() == [[0, 1], [5, 5]]
