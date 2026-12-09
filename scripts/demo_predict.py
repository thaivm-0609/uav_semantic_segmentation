"""Run a trained model on one UAV image or video."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.deep_learning.trainer import load_model, predict_mask
from src.traditional.svm_classifier import SuperpixelSVM
from src.utils.logger import apply_runtime_paths, get_device, load_config, set_seed, setup_logger
from data.dataloader import IMAGE_SUFFIXES, read_image_rgb
from src.utils.visualization import (
    class_index_to_rgb,
    save_comparison_figure,
    save_methods_comparison_figure,
)

logger = logging.getLogger("uavseg.demo")

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def resolve_demo_image_path(config: dict, image_path: Optional[str]) -> Path:
    """Return an explicit demo path or pick one image from the processed split.

    Args:
        config: Experiment configuration.
        image_path: User path, or ``None`` to use ``demo.split`` and ``demo.sample_index``.

    Returns:
        Resolved image path.

    Raises:
        FileNotFoundError: If no suitable image exists.
        IndexError: If ``sample_index`` is out of range.
    """
    if image_path:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Cannot find demo image: {path}")
        return path

    demo_cfg = config.get("demo", {})
    split = str(demo_cfg.get("split", "test"))
    index = int(demo_cfg.get("sample_index", 0))
    image_dir = Path(config["paths"]["processed_dir"]) / split / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"No processed images under {image_dir}. Run prepare_data first, "
            "or pass --image_path to demo."
        )
    images: list[Path] = []
    for suffix in sorted(IMAGE_SUFFIXES):
        images.extend(image_dir.glob(f"*{suffix}"))
    images = sorted({path.resolve() for path in images})
    if not images:
        raise FileNotFoundError(f"No images in {image_dir}.")
    if index < 0 or index >= len(images):
        raise IndexError(
            f"demo.sample_index={index} but split '{split}' has {len(images)} images (0..{len(images) - 1})."
        )
    chosen = images[index]
    logger.info("Demo image from %s split [%d]: %s", split, index, chosen.name)
    return chosen


def _load_predictors(config: dict):
    """Load every checkpoint that exists.

    Args:
        config: Experiment configuration.

    Returns:
        Tuple ``(svm_or_none, torch_model_or_none, device_or_none)``.
    """
    svm_model = None
    svm_path = Path(config["svm"]["model_path"])
    if svm_path.is_file():
        svm_model = SuperpixelSVM.load(str(svm_path), config)
    network = None
    device = None
    checkpoint = Path(config["deep_learning"]["checkpoint_path"])
    if checkpoint.is_file():
        device = get_device(str(config["project"].get("device", "auto")))
        network = load_model(str(checkpoint), config, device)
    if svm_model is None and network is None:
        raise FileNotFoundError(
            "No checkpoint found. Train a model with --mode train_traditional or --mode train_deep."
        )
    return svm_model, network, device


def _open_with_default_app(path: Path) -> None:
    """Open a file in the OS default viewer (e.g. Windows Photos).

    Args:
        path: Existing file path.
    """
    resolved = path.resolve()
    if not resolved.is_file():
        logger.warning("Cannot open missing file: %s", resolved)
        return
    try:
        if sys.platform == "win32":
            os.startfile(resolved)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(resolved)], check=False)
        else:
            subprocess.run(["xdg-open", str(resolved)], check=False)
        logger.info("Opened comparison figure: %s", resolved)
    except OSError as exc:
        logger.warning("Could not open %s: %s", resolved, exc)


def _overlay(image_rgb: np.ndarray, mask: np.ndarray, colors, alpha: float) -> np.ndarray:
    """Blend a class-color mask onto an RGB frame.

    Args:
        image_rgb: uint8 RGB frame.
        mask: Class-index mask at the same spatial size.
        colors: RGB palette.
        alpha: Opacity of the mask.

    Returns:
        uint8 RGB overlay.
    """
    color = class_index_to_rgb(mask, colors)
    blended = image_rgb.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha
    return blended.astype(np.uint8)


def _predict_frame(image_rgb: np.ndarray, config: dict, svm_model, network, device) -> np.ndarray:
    """Prefer the deep network for video-rate demo, otherwise use the SVM.

    Args:
        image_rgb: uint8 RGB frame.
        config: Experiment configuration.
        svm_model: Fitted SVM or ``None``.
        network: Torch model or ``None``.
        device: Torch device when ``network`` is set.

    Returns:
        Class-index mask.
    """
    if network is not None and device is not None:
        return predict_mask(network, image_rgb, config, device)
    return svm_model.predict_image(image_rgb)


def _run_image(path: Path, config: dict, svm_model, network, device) -> None:
    """Segment one still image and save per-method and side-by-side comparison figures.

    Args:
        path: Image path.
        config: Experiment configuration.
        svm_model: Optional SVM.
        network: Optional torch model.
        device: Device of ``network``.
    """
    image = read_image_rgb(path)
    figure_dir = Path(config["paths"]["figure_dir"])
    alpha = float(config.get("demo", {}).get("alpha", 0.5))
    colors = config["classes"]["colors"]
    names = config["classes"]["names"]
    svm_prediction = None
    deep_prediction = None
    if svm_model is not None:
        svm_prediction = svm_model.predict_image(image)
        save_comparison_figure(
            image, None, svm_prediction, colors, names,
            str(figure_dir / "demo_svm.png"),
            title=f"SVM demo: {path.name}",
            alpha=alpha,
        )
    if network is not None and device is not None:
        deep_prediction = predict_mask(network, image, config, device)
        save_comparison_figure(
            image, None, deep_prediction, colors, names,
            str(figure_dir / "demo_deep.png"),
            title=f"Deep demo: {path.name}",
            alpha=alpha,
        )
    comparison_path = figure_dir / "demo_comparison.png"
    save_methods_comparison_figure(
        image,
        svm_prediction,
        deep_prediction,
        colors,
        names,
        str(comparison_path),
        title=f"Demo: {path.name}",
        alpha=alpha,
    )
    logger.info("Demo figures written to %s (see demo_comparison.png)", figure_dir)
    if config.get("demo", {}).get("open_comparison", True):
        _open_with_default_app(comparison_path)


def _run_video(path: Path, config: dict, svm_model, network, device) -> None:
    """Write an overlay video. The deep model is used when its checkpoint exists.

    Args:
        path: Video path.
        config: Experiment configuration.
        svm_model: Optional SVM fallback.
        network: Optional torch model.
        device: Device of ``network``.
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    figure_dir = Path(config["paths"]["figure_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    destination = figure_dir / f"{path.stem}_overlay.mp4"
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    limit = int(config.get("demo", {}).get("max_video_frames", 300))
    alpha = float(config.get("demo", {}).get("alpha", 0.5))
    method = "deep" if network is not None else "svm"
    logger.info("Video demo uses the %s model. Writing %s", method, destination)
    written = 0
    while written < limit:
        ok, frame = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mask = _predict_frame(rgb, config, svm_model, network, device)
        overlay = _overlay(rgb, mask, config["classes"]["colors"], alpha)
        writer.write(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        written += 1
    capture.release()
    writer.release()
    logger.info("Wrote %d overlay frames to %s", written, destination)


def run(config_path: str, image_path: Optional[str]) -> None:
    """Segment a still image or a video.

    Args:
        config_path: Path to ``config.yaml``.
        image_path: Image or video path. When omitted, uses ``demo.split`` and
            ``demo.sample_index`` from the config (default: first test image).

    Raises:
        ValueError: If ``image_path`` is omitted and the input is a video path pattern
            that cannot be resolved from the dataset.
    """
    config = apply_runtime_paths(load_config(config_path))
    setup_logger("uavseg", config["paths"]["log_dir"])
    set_seed(int(config["project"]["seed"]))
    svm_model, network, device = _load_predictors(config)
    path = resolve_demo_image_path(config, image_path)
    if path.suffix.lower() in VIDEO_SUFFIXES:
        _run_video(path, config, svm_model, network, device)
    else:
        _run_image(path, config, svm_model, network, device)


if __name__ == "__main__":
    raise SystemExit("Use python main.py --mode demo [--image_path <file>]")
