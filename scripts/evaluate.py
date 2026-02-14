#!/usr/bin/env python3
"""Evaluate a trained EnCodec model on audio reconstruction quality.

Computes reconstruction metrics (L1, SI-SNR) on a held-out dataset
and optionally generates reconstructed audio samples for listening.

Usage:
    python scripts/evaluate.py --checkpoint outputs/best.pt --data eval_manifest.jsonl
    python scripts/evaluate.py --checkpoint outputs/best.pt --data eval_manifest.jsonl --generate-samples
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import torchaudio
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_dataloader
from src.models.encodec import build_encodec_model
from src.losses.sisnr import SISNR
from src.utils.checkpoint import load_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    sample_rate: int = 32000,
) -> dict:
    """Run evaluation on a dataset.

    Args:
        model: EnCodec model.
        dataloader: Evaluation data loader.
        device: Compute device.
        sample_rate: Audio sample rate.

    Returns:
        Dictionary of averaged metrics.
    """
    model.eval()
    sisnr_fn = SISNR(sample_rate=sample_rate)
    l1_fn = torch.nn.L1Loss()

    total_l1 = 0.0
    total_sisnr = 0.0
    n_batches = 0

    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        y = batch.to(device)

        y_pred, q_result = model(y)

        min_len = min(y.shape[-1], y_pred.shape[-1])
        y = y[..., :min_len]
        y_pred = y_pred[..., :min_len]

        total_l1 += l1_fn(y_pred, y).item()
        total_sisnr += sisnr_fn(y_pred, y).item()
        n_batches += 1

    if n_batches == 0:
        return {"l1": 0.0, "sisnr": 0.0}

    return {
        "l1": total_l1 / n_batches,
        "sisnr": total_sisnr / n_batches,
    }


@torch.no_grad()
def generate_samples(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    output_dir: Path,
    sample_rate: int = 32000,
    max_samples: int = 10,
) -> None:
    """Generate reconstructed audio samples for listening comparison.

    Saves original and reconstructed audio pairs to the output directory.

    Args:
        model: EnCodec model.
        dataloader: Data loader.
        device: Compute device.
        output_dir: Directory to save audio samples.
        sample_rate: Audio sample rate.
        max_samples: Maximum number of sample pairs to generate.
    """
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    n_generated = 0
    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        y = batch.to(device)

        y_pred, _ = model(y)
        min_len = min(y.shape[-1], y_pred.shape[-1])

        for i in range(y.shape[0]):
            if n_generated >= max_samples:
                return

            orig = y[i, :, :min_len].cpu()
            recon = y_pred[i, :, :min_len].cpu()

            torchaudio.save(
                str(output_dir / f"sample_{n_generated:03d}_original.wav"),
                orig, sample_rate,
            )
            torchaudio.save(
                str(output_dir / f"sample_{n_generated:03d}_reconstructed.wav"),
                recon, sample_rate,
            )
            n_generated += 1
            logger.info("Generated sample %d/%d", n_generated, max_samples)

    logger.info("Generated %d sample pairs in %s", n_generated, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained EnCodec model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to evaluation data manifest (JSONL)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Evaluation batch size (default: 32)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device (default: cuda)",
    )
    parser.add_argument(
        "--generate-samples", action="store_true",
        help="Generate reconstructed audio samples for listening",
    )
    parser.add_argument(
        "--samples-dir", type=str, default="./samples",
        help="Directory for generated samples (default: ./samples)",
    )
    parser.add_argument(
        "--max-samples", type=int, default=10,
        help="Maximum number of sample pairs to generate (default: 10)",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    logger.info("Using device: %s", device)

    # Load checkpoint
    state = load_checkpoint(args.checkpoint, device="cpu")
    cfg = state.get("cfg", {})

    model_cfg = cfg.get("model", {})
    sample_rate = model_cfg.get("sample_rate", 32000)

    # Build model
    model = build_encodec_model(cfg).to(device)

    # Load weights (prefer EMA if available)
    if "ema_model" in state:
        model.load_state_dict(state["ema_model"])
        logger.info("Loaded EMA model weights")
    else:
        model.load_state_dict(state["model"])
        logger.info("Loaded model weights")

    # Build dataloader
    dataloader = build_dataloader(
        manifest_path=args.data,
        batch_size=args.batch_size,
        sample_rate=sample_rate,
        channels=model_cfg.get("channels", 1),
        segment_duration=cfg.get("training", {}).get("segment_duration", 1.0),
        num_samples=cfg.get("dataset", {}).get("num_samples", {}).get("evaluate", 5000),
        shuffle=False,
    )

    # Evaluate
    metrics = evaluate(model, dataloader, device, sample_rate=sample_rate)
    logger.info("Evaluation Results:")
    logger.info("  L1 Loss:  %.6f", metrics["l1"])
    logger.info("  SI-SNR:   %.2f dB (negative = loss)", metrics["sisnr"])

    # Generate samples
    if args.generate_samples:
        generate_samples(
            model, dataloader, device,
            output_dir=Path(args.samples_dir),
            sample_rate=sample_rate,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()
