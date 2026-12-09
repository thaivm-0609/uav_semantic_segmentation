"""Command line entry point for the UAV semantic segmentation project.

Examples:
    python main.py --mode prepare_data --synthetic
    python main.py --mode train_traditional
    python main.py --mode train_deep
    python main.py --mode evaluate
    python main.py --mode demo
    python main.py --mode demo --image_path path\\to\\image.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def build_parser() -> argparse.ArgumentParser:
    """Create the project command line parser.

    Returns:
        Parser with ``--mode``, ``--config``, ``--image_path``, ``--synthetic``, and ``--force``.
    """
    parser = argparse.ArgumentParser(description="UAV semantic segmentation pipeline (ĐT10).")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["prepare_data", "train_traditional", "train_deep", "evaluate", "demo"],
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to the YAML experiment file.",
    )
    parser.add_argument(
        "--image_path",
        default=None,
        help="Image or video for --mode demo. If omitted, uses demo.split/sample_index in config.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="With prepare_data, write the built-in synthetic UAV set.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With prepare_data, replace an existing processed split.",
    )
    return parser


def main() -> None:
    """Dispatch the selected pipeline stage."""
    args = build_parser().parse_args()
    logging.getLogger("uavseg").info("mode=%s config=%s", args.mode, args.config)
    if args.mode == "prepare_data":
        from scripts.prepare_data import run as prepare_data

        prepare_data(args.config, synthetic=args.synthetic, force=args.force)
    elif args.mode == "train_traditional":
        from scripts.train_traditional import run as train_traditional

        train_traditional(args.config)
    elif args.mode == "train_deep":
        from scripts.train_deep_learning import run as train_deep

        train_deep(args.config)
    elif args.mode == "evaluate":
        from scripts.compare_models import run as compare_models

        compare_models(args.config)
    elif args.mode == "demo":
        from scripts.demo_predict import run as demo_predict

        demo_predict(args.config, args.image_path)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
