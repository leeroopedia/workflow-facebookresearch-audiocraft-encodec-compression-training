#!/usr/bin/env python3
"""Train an EnCodec neural audio compression model.

Trains a SEANet encoder-decoder with Residual Vector Quantization
using reconstruction, spectral, and adversarial losses with
gradient-based loss balancing.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --output-dir ./my_run
    python scripts/train.py --config config/default.yaml --epochs 100 --lr 1e-4
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_dataloader
from src.training.compression_solver import CompressionSolver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply command-line overrides to config.

    Args:
        cfg: Base configuration dictionary.
        args: Parsed command-line arguments.

    Returns:
        Updated configuration.
    """
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.lr is not None:
        cfg.setdefault("training", {})["lr"] = args.lr
    if args.batch_size is not None:
        cfg.setdefault("training", {})["batch_size"] = args.batch_size
    if args.sample_rate is not None:
        cfg.setdefault("model", {})["sample_rate"] = args.sample_rate
    if args.output_dir is not None:
        cfg.setdefault("checkpoint", {})["output_dir"] = args.output_dir
    if args.train_manifest is not None:
        cfg.setdefault("dataset", {})["train_path"] = args.train_manifest
    if args.valid_manifest is not None:
        cfg.setdefault("dataset", {})["valid_path"] = args.valid_manifest

    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an EnCodec neural audio compression model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--train-manifest", type=str, default=None,
        help="Path to training data JSONL manifest",
    )
    parser.add_argument(
        "--valid-manifest", type=str, default=None,
        help="Path to validation data JSONL manifest",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--sample-rate", type=int, default=None, help="Audio sample rate")
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Training device (default: cuda)",
    )
    args = parser.parse_args()

    # Load and merge config
    logger.info("Loading config from %s", args.config)
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args)

    # Resolve dataset paths
    dataset_cfg = cfg.get("dataset", {})
    train_path = dataset_cfg.get("train_path")
    valid_path = dataset_cfg.get("valid_path")

    if train_path is None:
        logger.error(
            "No training manifest specified. Use --train-manifest or set "
            "dataset.train_path in config."
        )
        sys.exit(1)

    # Build data loaders
    import torch
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    logger.info("Using device: %s", device)

    model_cfg = cfg.get("model", {})
    training_cfg = cfg.get("training", {})

    train_loader = build_dataloader(
        manifest_path=train_path,
        batch_size=training_cfg.get("batch_size", 64),
        sample_rate=model_cfg.get("sample_rate", 32000),
        channels=model_cfg.get("channels", 1),
        segment_duration=training_cfg.get("segment_duration", 1.0),
        num_samples=dataset_cfg.get("num_samples", {}).get("train", 500000),
    )

    valid_loader = None
    if valid_path is not None:
        valid_loader = build_dataloader(
            manifest_path=valid_path,
            batch_size=training_cfg.get("batch_size", 64),
            sample_rate=model_cfg.get("sample_rate", 32000),
            channels=model_cfg.get("channels", 1),
            segment_duration=training_cfg.get("segment_duration", 1.0),
            num_samples=dataset_cfg.get("num_samples", {}).get("valid", 10000),
            shuffle=False,
        )

    # Build solver
    solver = CompressionSolver(cfg, device=device)

    # Resume from checkpoint
    if args.resume:
        solver.load(args.resume)
        logger.info("Resumed from checkpoint: %s", args.resume)

    # Log model info
    n_params = sum(p.numel() for p in solver.model.parameters())
    logger.info("Model parameters: %.2fM", n_params / 1e6)
    logger.info("Training config: epochs=%d, batch_size=%d, lr=%s",
                training_cfg.get("epochs", 200),
                training_cfg.get("batch_size", 64),
                training_cfg.get("lr", 3e-4))

    # Train
    output_dir = cfg.get("checkpoint", {}).get("output_dir", "./outputs")
    solver.train(train_loader, valid_loader, output_dir=output_dir)

    logger.info("Training completed successfully.")


if __name__ == "__main__":
    main()
