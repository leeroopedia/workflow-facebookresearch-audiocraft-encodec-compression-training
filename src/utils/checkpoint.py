"""Checkpoint management utilities.

Provides functions for saving and loading training checkpoints
with proper device mapping and error handling.
"""

import logging
import typing as tp
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def save_checkpoint(
    state: dict,
    path: tp.Union[str, Path],
) -> None:
    """Save a training checkpoint.

    Args:
        state: Checkpoint state dictionary containing model weights,
            optimizer state, epoch, and other training state.
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save to temp file first, then rename for atomicity
    tmp_path = path.with_suffix(".tmp")
    torch.save(state, tmp_path)
    tmp_path.rename(path)

    size_mb = path.stat().st_size / 1e6
    logger.info("Saved checkpoint to %s (%.1f MB)", path, size_mb)


def load_checkpoint(
    path: tp.Union[str, Path],
    device: tp.Union[str, torch.device] = "cpu",
) -> dict:
    """Load a training checkpoint.

    Args:
        path: Checkpoint file path.
        device: Device to map tensors to.

    Returns:
        Checkpoint state dictionary.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(path, map_location=device, weights_only=False)
    logger.info("Loaded checkpoint from %s", path)
    return state
