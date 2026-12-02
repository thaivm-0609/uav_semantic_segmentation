"""Quantitative comparison of Superpixel+SVM and the deep segmentation model."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np

from data.dataloader import UAVDataset, create_dataloaders
from scripts.train_traditional import evaluate_svm
from src.deep_learning.trainer import load_model, predict_mask
from src.evaluation.benchmark import measure_latency
from src.evaluation.metrics import confusion_matrix, format_score_line, scores_from_confusion
from src.traditional.svm_classifier import SuperpixelSVM
from src.utils.logger import apply_runtime_paths, get_device, load_config, set_seed, setup_logger
from src.utils.visualization import save_confusion_matrix, save_iou_chart

logger = logging.getLogger("uavseg.compare")


def _select_split(config: dict) -> str:
    """Pick the evaluation split, falling back to val then train.

    Args:
        config: Experiment configuration.

    Returns:
        Split name that contains at least one image.

    Raises:
        FileNotFoundError: If no processed split exists.
    """
    preferred = str(config.get("evaluation", {}).get("split", "test"))
    processed = Path(config["paths"]["processed_dir"])
    for split in (preferred, "val", "train"):
        image_dir = processed / split / "images"
        if image_dir.is_dir() and any(image_dir.glob("*")):
            return split
    raise FileNotFoundError(f"No processed images under {processed}. Run prepare_data first.")


def _evaluate_deep(model, loader, config: dict) -> dict:
    """Score a torch model on a dataloader that already resizes masks.

    Args:
        model: Network in front of ``predict``-style logits.
        loader: Validation or test loader.
        config: Experiment configuration.

    Returns:
        Score dictionary with a confusion matrix.
    """
    import torch

    num_classes = int(config["classes"]["num_classes"])
    ignore_index = int(config["classes"]["ignore_index"])
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    device = next(model.parameters()).device
    model.eval()
    for images, masks in loader:
        images = images.to(device)
        with torch.inference_mode():
            prediction = model(images).argmax(dim=1).cpu().numpy()
        matrix += confusion_matrix(prediction, masks.numpy(), num_classes, ignore_index)
    scores = scores_from_confusion(matrix, config["classes"]["names"])
    scores["confusion"] = matrix
    return scores


def _csv_number(value: object) -> str:
    """Format a metric for CSV, using an empty cell for missing classes."""
    if value is None:
        return ""
    number = float(value)
    if np.isnan(number):
        return ""
    return f"{number:.6f}"


def _write_reports(
    rows: List[Dict[str, object]],
    class_names: List[str],
    report_dir: Path,
    figure_dir: Path,
) -> None:
    """Write the CSV summary, a Markdown table, and the IoU bar chart.

    Args:
        rows: One dict per method. IoU values are stored under ``iou``.
        class_names: Column order for per-class IoU.
        report_dir: Directory for the CSV and Markdown report.
        figure_dir: Directory for ``iou_comparison.png``.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "metrics_summary.csv"
    headers = ["method", "pixel_accuracy", "miou", *[f"iou_{name}" for name in class_names], "latency_ms", "fps"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            record = {
                "method": row["method"],
                "pixel_accuracy": _csv_number(row["pixel_accuracy"]),
                "miou": _csv_number(row["miou"]),
                "latency_ms": _csv_number(row["latency_ms"]),
                "fps": _csv_number(row["fps"]),
            }
            for name, value in zip(class_names, row["iou"]):
                record[f"iou_{name}"] = _csv_number(value)
            writer.writerow(record)

    lines = [
        "# So sánh định lượng",
        "",
        "Pixel Accuracy = tổng TP / tổng pixel. IoU_c = TP_c / (TP_c + FP_c + FN_c). mIoU là trung bình IoU của các lớp có mẫu số khác 0.",
        "Latency là thời gian suy luận end-to-end trên một ảnh (ms), đã gồm tiền xử lý của từng phương pháp.",
        "",
        "| Phương pháp | Pixel Accuracy | mIoU | Latency (ms) | FPS |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {float(row['pixel_accuracy']):.4f} | {float(row['miou']):.4f} | "
            f"{float(row['latency_ms']):.2f} | {float(row['fps']):.2f} |"
        )
    lines.extend(["", "## IoU từng lớp", ""])
    header = "| Phương pháp | " + " | ".join(class_names) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join(["---:"] * len(class_names)) + " |")
    for row in rows:
        cells = []
        for value in row["iou"]:
            cells.append("" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{float(value):.4f}")
        lines.append(f"| {row['method']} | " + " | ".join(cells) + " |")
    (report_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_iou_chart(
        class_names,
        {str(row["method"]): row["iou"] for row in rows},
        str(figure_dir / "iou_comparison.png"),
    )
    logger.info("Wrote %s and %s", csv_path, report_dir / "comparison.md")


def run(config_path: str) -> None:
    """Compare every trained method that has a checkpoint on disk.

    Args:
        config_path: Path to ``config.yaml``.
    """
    config = apply_runtime_paths(load_config(config_path))
    setup_logger("uavseg", config["paths"]["log_dir"])
    set_seed(int(config["project"]["seed"]))
    split = _select_split(config)
    dataset = UAVDataset(config["paths"]["processed_dir"], split, config, augment=False)
    image, _ = dataset.read_numpy(0)
    class_names = list(config["classes"]["names"])
    warmup = int(config["evaluation"].get("warmup_iters", 2))
    iterations = int(config["evaluation"].get("measure_iters", 10))
    rows: List[Dict[str, object]] = []
    figure_dir = Path(config["paths"]["figure_dir"])

    svm_path = Path(config["svm"]["model_path"])
    if svm_path.is_file():
        classifier = SuperpixelSVM.load(str(svm_path), config)
        scores = evaluate_svm(classifier, dataset, config)
        timing = measure_latency(lambda: classifier.predict_image(image), warmup=warmup, iterations=iterations)
        logger.info("%s | latency=%.2f ms | fps=%.2f", format_score_line("Superpixel+SVM", scores), timing["latency_ms"], timing["fps"])
        save_confusion_matrix(
            scores["confusion"],
            class_names,
            str(figure_dir / "svm_confusion.png"),
            title=f"SVM confusion ({split})",
        )
        rows.append(
            {
                "method": "Superpixel+SVM",
                "pixel_accuracy": scores["pixel_accuracy"],
                "miou": scores["miou"],
                "iou": scores["iou_per_class"],
                "latency_ms": timing["latency_ms"],
                "fps": timing["fps"],
            }
        )
    else:
        logger.warning("SVM checkpoint not found: %s", svm_path)

    checkpoint = Path(config["deep_learning"]["checkpoint_path"])
    if checkpoint.is_file():
        device = get_device(str(config["project"].get("device", "auto")))
        model = load_model(str(checkpoint), config, device)
        loaders = create_dataloaders(config, splits=(split,), augment_train=False)
        scores = _evaluate_deep(model, loaders[split], config)
        timing = measure_latency(
            lambda: predict_mask(model, image, config, device),
            warmup=warmup,
            iterations=iterations,
            device=device,
        )
        logger.info("%s | latency=%.2f ms | fps=%.2f", format_score_line(config["deep_learning"]["model"], scores), timing["latency_ms"], timing["fps"])
        save_confusion_matrix(
            scores["confusion"],
            class_names,
            str(figure_dir / "unet_confusion.png"),
            title=f"Deep model confusion ({split})",
        )
        rows.append(
            {
                "method": str(config["deep_learning"]["model"]),
                "pixel_accuracy": scores["pixel_accuracy"],
                "miou": scores["miou"],
                "iou": scores["iou_per_class"],
                "latency_ms": timing["latency_ms"],
                "fps": timing["fps"],
            }
        )
    else:
        logger.warning("Deep checkpoint not found: %s", checkpoint)

    if not rows:
        raise FileNotFoundError("Train at least one model before --mode evaluate.")
    _write_reports(rows, class_names, Path(config["paths"]["report_dir"]), figure_dir)


if __name__ == "__main__":
    run("config/config.yaml")
