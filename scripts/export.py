#!/usr/bin/env python3
"""Export a trained EnCodec model to inference-ready format.

Strips training state (optimizer, discriminator, etc.) and saves only
the model weights and configuration needed for inference and use as
an audio tokenizer in downstream models like MusicGen.

Usage:
    python scripts/export.py --checkpoint outputs/best.pt --output exported/encodec_32khz.pt
    python scripts/export.py --checkpoint outputs/best.pt --output exported/encodec_32khz.pt --verify
    python scripts/export.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.export import export_encodec, load_exported_model
from src.models.encodec import build_encodec_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def verify_export(export_path: str, device: str = "cpu") -> bool:
    """Verify that an exported model can be loaded and runs inference.

    Args:
        export_path: Path to exported model file.
        device: Device for verification.

    Returns:
        True if verification passes.
    """
    logger.info("Verifying exported model...")

    state_dict, cfg = load_exported_model(export_path, device=device)

    if not cfg:
        logger.warning("No configuration found in export. Cannot build model for verification.")
        return False

    model = build_encodec_model(cfg)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    # Run a test forward pass
    sample_rate = cfg.get("model", {}).get("sample_rate", 32000)
    channels = cfg.get("model", {}).get("channels", 1)
    duration = 1.0  # 1 second test
    n_samples = int(sample_rate * duration)

    test_input = torch.randn(1, channels, n_samples, device=device)
    with torch.no_grad():
        output, q_result = model(test_input)

    logger.info("Verification passed:")
    logger.info("  Input shape:  %s", list(test_input.shape))
    logger.info("  Output shape: %s", list(output.shape))
    logger.info("  Codes shape:  %s", list(q_result.codes.shape))
    logger.info("  Bandwidth:    %.2f kbps", q_result.bandwidth.item())

    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a trained EnCodec model for inference.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to training checkpoint (e.g., outputs/best.pt)",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Output path for exported model",
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Verify the exported model by running a test forward pass",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device for verification (default: cpu)",
    )
    args = parser.parse_args()

    # Export
    out_path = export_encodec(args.checkpoint, args.output)
    logger.info("Export complete: %s", out_path)

    # Verify
    if args.verify:
        success = verify_export(str(out_path), device=args.device)
        if success:
            logger.info("Model verification PASSED")
        else:
            logger.error("Model verification FAILED")
            sys.exit(1)

    logger.info(
        "The exported model can be loaded with:\n"
        "  from src.utils.export import load_exported_model\n"
        "  state_dict, cfg = load_exported_model('%s')",
        out_path,
    )


if __name__ == "__main__":
    main()
