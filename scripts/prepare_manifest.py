#!/usr/bin/env python3
"""Prepare a JSONL manifest file from a directory of audio files.

Scans a directory for audio files and creates a manifest with metadata
(path, duration, sample_rate) required by the AudioDataset.

Usage:
    python scripts/prepare_manifest.py --audio-dir /path/to/audio --output data/train.jsonl
    python scripts/prepare_manifest.py --audio-dir /path/to/audio --output data/train.jsonl --extensions .wav .flac
    python scripts/prepare_manifest.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torchaudio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac"}


def get_audio_info(path: Path) -> dict:
    """Get audio file metadata.

    Args:
        path: Path to audio file.

    Returns:
        Dictionary with path, duration, and sample_rate.
    """
    info = torchaudio.info(str(path))
    duration = info.num_frames / info.sample_rate
    return {
        "path": str(path.resolve()),
        "duration": round(duration, 4),
        "sample_rate": info.sample_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create JSONL manifest from audio directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--audio-dir", type=str, required=True,
        help="Directory containing audio files",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Output JSONL manifest path",
    )
    parser.add_argument(
        "--extensions", nargs="+", default=None,
        help="Audio file extensions to include (default: .wav .flac .mp3 .ogg .opus .m4a .aac)",
    )
    parser.add_argument(
        "--min-duration", type=float, default=0.5,
        help="Minimum audio duration in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--max-duration", type=float, default=None,
        help="Maximum audio duration in seconds (default: no limit)",
    )
    parser.add_argument(
        "--recursive", action="store_true", default=True,
        help="Search subdirectories recursively (default: True)",
    )
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)
    if not audio_dir.is_dir():
        logger.error("Audio directory not found: %s", audio_dir)
        sys.exit(1)

    extensions = set(args.extensions) if args.extensions else AUDIO_EXTENSIONS

    # Find audio files
    if args.recursive:
        files = [f for f in audio_dir.rglob("*") if f.suffix.lower() in extensions]
    else:
        files = [f for f in audio_dir.iterdir() if f.suffix.lower() in extensions]

    files.sort()
    logger.info("Found %d audio files in %s", len(files), audio_dir)

    # Build manifest
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_skipped = 0

    with open(output_path, "w") as f:
        for i, audio_path in enumerate(files):
            try:
                info = get_audio_info(audio_path)

                # Filter by duration
                if info["duration"] < args.min_duration:
                    n_skipped += 1
                    continue
                if args.max_duration and info["duration"] > args.max_duration:
                    n_skipped += 1
                    continue

                f.write(json.dumps(info) + "\n")
                n_written += 1

                if (i + 1) % 1000 == 0:
                    logger.info("Processed %d/%d files...", i + 1, len(files))

            except Exception as e:
                logger.warning("Error processing %s: %s", audio_path, e)
                n_skipped += 1

    logger.info(
        "Manifest written to %s: %d entries (%d skipped)",
        output_path, n_written, n_skipped,
    )


if __name__ == "__main__":
    main()
