"""Train U-Net or DeepLabV3 and export validation metrics."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from data.dataloader import create_dataloaders
from src.deep_learning.trainer import Trainer, load_model
from src.deep_learning.unet_model import build_model
from src.evaluation.metrics import format_score_line
from src.utils.logger import apply_runtime_paths, get_device, load_config, set_seed, setup_logger
from src.utils.visualization import save_confusion_matrix, save_training_history

logger = logging.getLogger("uavseg.train_deep")


def _json_ready(value):
    """Convert NumPy scalars and NaN into JSON values."""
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


def run(config_path: str) -> None:
    """Train the deep model configured in YAML.

    The checkpoint with the highest validation mIoU is reloaded and scored
    again. History, that confusion matrix, and ``reports/deep_metrics.json``
    are written for the report. ``scripts/compare_models.py`` measures the
    held-out split and the inference latency of the same checkpoint.

    Args:
        config_path: Path to ``config.yaml``.
    """
    config = apply_runtime_paths(load_config(config_path))
    setup_logger("uavseg", config["paths"]["log_dir"])
    set_seed(int(config["project"]["seed"]))
    device = get_device(str(config["project"].get("device", "auto")))
    logger.info("Training on %s", device)

    loaders = create_dataloaders(config, splits=("train", "val"), augment_train=True)
    if "train" not in loaders or "val" not in loaders:
        raise FileNotFoundError("Deep training needs both processed/train and processed/val.")

    model = build_model(config)
    trainer = Trainer(model, config, device, loaders["train"], loaders["val"])
    history = trainer.fit()

    report_dir = Path(config["paths"]["report_dir"])
    figure_dir = Path(config["paths"]["figure_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    save_training_history(history, str(figure_dir / "unet_training.png"))

    best = trainer.best_path
    if best.is_file():
        trainer.model = load_model(str(best), config, device)
    scores = trainer.validate()
    logger.info(format_score_line("deep/val", scores))
    payload = {key: value for key, value in scores.items() if key != "confusion"}
    payload["split"] = "val"
    payload["best_miou"] = trainer.best_miou
    payload["history"] = history
    (report_dir / "deep_metrics.json").write_text(
        json.dumps(_json_ready(payload), indent=2),
        encoding="utf-8",
    )
    save_confusion_matrix(
        scores["confusion"],
        config["classes"]["names"],
        str(figure_dir / "unet_confusion.png"),
        title="Deep model confusion (val)",
    )


if __name__ == "__main__":
    run("config/config.yaml")
