"""Logging, configuration loading, and reproducible seeds."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


def project_root() -> Path:
    """Return the repository root (directory that contains ``config`` and ``src``).

    Returns:
        Absolute path to the project root.
    """
    return Path(__file__).resolve().parents[2]


def resolve_path(path_str: str, root: Optional[Path] = None) -> Path:
    """Resolve a config path against the project root when it is relative.

    Args:
        path_str: Absolute or project-relative path.
        root: Base directory. Defaults to the project root.

    Returns:
        Absolute path.
    """
    path = Path(path_str)
    if path.is_absolute():
        return path
    base = root if root is not None else project_root()
    return (base / path).resolve()


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML experiment file.

    Args:
        path: Path to ``config.yaml``. Relative paths use the project root
            only when the file is not found from the current working directory.

    Returns:
        Nested configuration dictionary.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
    """
    config_path = Path(path)
    if not config_path.is_file():
        config_path = resolve_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got {type(data)!r}")
    return data


def set_seed(seed: int) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch when it is installed.

    Args:
        seed: Non-negative integer seed shared by every experiment entry point.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(
    name: str = "uavseg",
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure a stream logger and an optional UTF-8 log file.

    Repeated calls return the same logger without stacking handlers.

    Args:
        name: Logger name. Child loggers should use the ``uavseg.*`` prefix.
        log_dir: Directory for ``uavseg.log``. ``None`` keeps console output only.
        level: Logging level.

    Returns:
        Configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(directory / "uavseg.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def apply_runtime_paths(config: Dict[str, Any], root: Optional[Path] = None) -> Dict[str, Any]:
    """Resolve relative artifact paths and return the same config object.

    Args:
        config: Experiment dictionary loaded from YAML.
        root: Project root. Defaults to :func:`project_root`.

    Returns:
        The mutated configuration with absolute ``paths``, SVM, and checkpoint paths.
    """
    base = root if root is not None else project_root()
    for key, value in config.get("paths", {}).items():
        config["paths"][key] = str(resolve_path(str(value), base))
    if "model_path" in config.get("svm", {}):
        config["svm"]["model_path"] = str(resolve_path(str(config["svm"]["model_path"]), base))
    checkpoint = config.get("deep_learning", {}).get("checkpoint_path")
    if checkpoint:
        config["deep_learning"]["checkpoint_path"] = str(resolve_path(str(checkpoint), base))
    return config


def get_device(preference: str = "auto"):
    """Select GPU when this PyTorch build can see one, otherwise CPU.

    ``auto`` and ``cuda`` both use CUDA when ``torch.cuda.is_available()`` is
    true. A CPU-only wheel, a missing NVIDIA driver, or ``preference=cpu``
    keeps training on CPU. The SVM baseline always stays on CPU because it
    uses scikit-learn.

    Args:
        preference: ``auto``, ``cpu``, or ``cuda``. Unknown values are treated
            as ``auto``.

    Returns:
        ``torch.device("cuda")`` when a GPU is usable, otherwise
        ``torch.device("cpu")``.
    """
    import torch

    normalized = (preference or "auto").lower().strip()
    logger = logging.getLogger("uavseg")
    if normalized not in {"auto", "cpu", "cuda"}:
        logger.warning("Unknown project.device '%s'. Using auto.", preference)
        normalized = "auto"

    if normalized != "cpu" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("Using GPU: %s", gpu_name)
        return torch.device("cuda")

    if normalized == "cpu":
        logger.info("Using CPU because project.device=cpu.")
        return torch.device("cpu")

    build = torch.__version__
    if getattr(torch.version, "cuda", None) is None or "+cpu" in build:
        logger.warning(
            "PyTorch %s is a CPU build, so the NVIDIA GPU cannot be used. "
            "Training will run on CPU. Install the CUDA 12.6 wheel "
            "(Pascal cards such as the GTX 1050 need this build, not the default cu128 wheel): "
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126",
            build,
        )
    else:
        logger.warning(
            "PyTorch %s was built with CUDA %s, but no GPU is visible. "
            "Update the NVIDIA driver, then training can use the GPU. This run uses CPU.",
            build,
            torch.version.cuda,
        )
    return torch.device("cpu")
