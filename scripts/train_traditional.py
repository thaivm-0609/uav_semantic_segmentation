"""Train the superpixel + color/Gabor + SVM baseline and score it."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from data.dataloader import UAVDataset
from src.evaluation.metrics import confusion_matrix, format_score_line, scores_from_confusion
from src.preprocessing.superpixel import segment_superpixels
from src.traditional.feature_extractor import SuperpixelFeatureExtractor
from src.traditional.svm_classifier import SuperpixelSVM, majority_labels, subsample_rows
from src.utils.logger import apply_runtime_paths, load_config, set_seed, setup_logger
from src.utils.visualization import save_comparison_figure, save_confusion_matrix

logger = logging.getLogger("uavseg.train_traditional")


def _resize_pair(image: np.ndarray, mask: np.ndarray, width: int, height: int):
    """Resize an image and a mask to the training resolution.

    Args:
        image: uint8 RGB image.
        mask: Class-index mask.
        width: Target width.
        height: Target height.

    Returns:
        Tuple of resized image and int64 mask.
    """
    resized_image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    resized_mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return resized_image, resized_mask.astype(np.int64)


def _collect_training_table(dataset: UAVDataset, config: dict):
    """Turn a sample of training images into a superpixel feature table.

    Args:
        dataset: Training dataset. Augmentation is not used; pixels are read raw.
        config: Experiment configuration.

    Returns:
        Tuple ``(features, labels)`` for regions that have a valid majority class.
    """
    height = int(config["image"]["height"])
    width = int(config["image"]["width"])
    num_classes = int(config["classes"]["num_classes"])
    ignore_index = int(config["classes"]["ignore_index"])
    max_images = int(config["svm"].get("max_images", len(dataset)))
    extractor = SuperpixelFeatureExtractor(config)
    feature_rows = []
    label_rows = []
    limit = min(len(dataset), max_images if max_images > 0 else len(dataset))
    for index in range(limit):
        image, mask = dataset.read_numpy(index)
        image, mask = _resize_pair(image, mask, width, height)
        superpixels = segment_superpixels(image, config)
        features = extractor.extract(image, superpixels)
        votes = majority_labels(superpixels, mask, num_classes, ignore_index)
        keep = votes != ignore_index
        feature_rows.append(features[keep])
        label_rows.append(votes[keep])
        logger.info(
            "Encoded training image %d/%d | superpixels used=%d",
            index + 1,
            limit,
            int(keep.sum()),
        )
    features = np.concatenate(feature_rows, axis=0)
    labels = np.concatenate(label_rows, axis=0)
    return subsample_rows(
        features,
        labels,
        max_samples=int(config["svm"].get("max_samples", 0)),
        seed=int(config["project"]["seed"]),
    )


def evaluate_svm(model: SuperpixelSVM, dataset: UAVDataset, config: dict) -> dict:
    """Score a fitted SVM on a labeled split.

    Args:
        model: Fitted superpixel SVM.
        dataset: Validation or test dataset.
        config: Experiment configuration.

    Returns:
        Score dictionary including the confusion matrix.
    """
    num_classes = int(config["classes"]["num_classes"])
    ignore_index = int(config["classes"]["ignore_index"])
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for index in range(len(dataset)):
        image, mask = dataset.read_numpy(index)
        prediction = model.predict_image(image)
        if prediction.shape != mask.shape:
            prediction = cv2.resize(
                prediction.astype(np.uint8),
                (mask.shape[1], mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        matrix += confusion_matrix(prediction, mask, num_classes, ignore_index)
    scores = scores_from_confusion(matrix, config["classes"]["names"])
    scores["confusion"] = matrix
    return scores


def run(config_path: str) -> None:
    """Train the classical baseline and write metrics plus a preview figure.

    Args:
        config_path: Path to ``config.yaml``.
    """
    config = apply_runtime_paths(load_config(config_path))
    setup_logger("uavseg", config["paths"]["log_dir"])
    set_seed(int(config["project"]["seed"]))
    processed = config["paths"]["processed_dir"]
    train_set = UAVDataset(processed, "train", config, augment=False)
    features, labels = _collect_training_table(train_set, config)
    classifier = SuperpixelSVM(config)
    classifier.fit(features, labels)
    classifier.save(config["svm"]["model_path"])

    eval_split = "val" if (Path(processed) / "val" / "images").is_dir() else "train"
    eval_set = UAVDataset(processed, eval_split, config, augment=False)
    scores = evaluate_svm(classifier, eval_set, config)
    logger.info(format_score_line(f"SVM/{eval_split}", scores))

    report_dir = Path(config["paths"]["report_dir"])
    figure_dir = Path(config["paths"]["figure_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    serializable = {
        key: value
        for key, value in scores.items()
        if key != "confusion"
    }
    serializable["split"] = eval_split
    (report_dir / "traditional_metrics.json").write_text(
        json.dumps(_json_ready(serializable), indent=2),
        encoding="utf-8",
    )
    save_confusion_matrix(
        scores["confusion"],
        config["classes"]["names"],
        str(figure_dir / "svm_confusion.png"),
        title=f"SVM confusion ({eval_split})",
    )
    image, mask = eval_set.read_numpy(0)
    prediction = classifier.predict_image(image)
    save_comparison_figure(
        image,
        mask,
        prediction,
        config["classes"]["colors"],
        config["classes"]["names"],
        str(figure_dir / "svm_preview.png"),
        title="Superpixel + SVM",
    )


def _json_ready(value):
    """Replace NaN with None so the metrics file is valid JSON."""
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (np.floating, np.integer)):
        number = value.item()
        if isinstance(number, float) and np.isnan(number):
            return None
        return number
    return value


if __name__ == "__main__":
    run("config/config.yaml")
