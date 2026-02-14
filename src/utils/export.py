"""Model export utilities.

Exports trained EnCodec checkpoints to a lightweight format
suitable for use as an audio tokenizer in downstream models.

Based on AudioCraft's export utilities (audiocraft/utils/export.py).
"""

import logging
import typing as tp
from pathlib import Path

import torch
import yaml

logger = logging.getLogger(__name__)

VERSION = "1.0.0"


def export_encodec(
    checkpoint_path: tp.Union[str, Path],
    out_file: tp.Union[str, Path],
) -> Path:
    """Export a trained EnCodec checkpoint to inference-ready format.

    Strips optimizer state, discriminator weights, and training metadata,
    keeping only the model weights and configuration needed for inference.

    The exported file contains:
    - ``best_state``: Model state dict (weights only)
    - ``xp.cfg``: Training configuration as YAML string
    - ``version``: Export format version
    - ``exported``: Boolean flag (True)

    Args:
        checkpoint_path: Path to the training checkpoint file.
        out_file: Output path for the exported model file.

    Returns:
        Path to the exported file.

    Example:
        >>> from src.utils.export import export_encodec
        >>> export_encodec("outputs/best.pt", "exported/encodec_32khz.pt")
    """
    checkpoint_path = Path(checkpoint_path)
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading checkpoint from %s", checkpoint_path)
    pkg = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Extract model state
    if "ema_model" in pkg:
        best_state = pkg["ema_model"]
        logger.info("Using EMA model state for export")
    elif "model" in pkg:
        best_state = pkg["model"]
        logger.info("Using model state for export")
    elif "best_state" in pkg:
        best_state = pkg["best_state"]
    else:
        raise ValueError(f"No model state found in checkpoint. Keys: {list(pkg.keys())}")

    # Extract config
    cfg = pkg.get("cfg", {})
    if isinstance(cfg, dict):
        cfg_str = yaml.dump(cfg, default_flow_style=False)
    else:
        cfg_str = str(cfg)

    # Save export
    export_pkg = {
        "best_state": best_state,
        "xp.cfg": cfg_str,
        "version": VERSION,
        "exported": True,
    }

    torch.save(export_pkg, out_file)
    logger.info("Exported model to %s (%.1f MB)", out_file, out_file.stat().st_size / 1e6)

    return out_file


def load_exported_model(
    path: tp.Union[str, Path],
    device: tp.Union[str, torch.device] = "cpu",
) -> tp.Tuple[dict, dict]:
    """Load an exported EnCodec model.

    Args:
        path: Path to the exported model file.
        device: Device to load the model on.

    Returns:
        Tuple of (state_dict, config_dict).
    """
    pkg = torch.load(path, map_location=device, weights_only=False)

    if not pkg.get("exported", False):
        logger.warning("File does not appear to be an exported model")

    state_dict = pkg.get("best_state", {})
    cfg_str = pkg.get("xp.cfg", "")

    if isinstance(cfg_str, str):
        try:
            cfg = yaml.safe_load(cfg_str) or {}
        except yaml.YAMLError:
            cfg = {}
    else:
        cfg = cfg_str if isinstance(cfg_str, dict) else {}

    return state_dict, cfg
