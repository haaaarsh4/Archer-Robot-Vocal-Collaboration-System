#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import requests
from loguru import logger

SOURCE_DIR = Path(__file__).parent / "source_takes"
OUTPUT_DIR = Path(__file__).parent / "samples" / "neural"


def build(server_url: str, voice_index: int, force: bool) -> None:
    if not SOURCE_DIR.exists():
        logger.error(
            f"No source takes found at {SOURCE_DIR}. Record a few short "
            "WAV takes there first, see the module docstring above for "
            "naming and what to actually say."
        )
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    takes = sorted(SOURCE_DIR.glob("*.wav"))
    if not takes:
        logger.error(f"{SOURCE_DIR} exists but has no .wav files in it yet.")
        return

    converted, skipped, failed = 0, 0, 0

    for take_path in takes:
        out_path = OUTPUT_DIR / take_path.name
        if out_path.exists() and not force:
            logger.info(f"Skipping {take_path.name} (already converted, pass --force to redo it)")
            skipped += 1
            continue

        logger.info(f"Converting {take_path.name} through the neural voice, this may take a bit...")
        try:
            with open(take_path, "rb") as f:
                resp = requests.post(
                    f"{server_url}/api/neural/convert-track",
                    files={"file": (take_path.name, f, "audio/wav")},
                    data={"voice_index": str(voice_index)},
                    timeout=300,
                )
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            logger.info(f"Saved {out_path}")
            converted += 1
        except requests.exceptions.RequestException as e:
            logger.error(
                f"Couldn't convert {take_path.name}: {e}\n"
                "Check that server.py is running with the neural stage "
                "enabled and that neural_env/rvc_server.py is up. This "
                "script needs the neural pipeline running once, offline. "
                "The live singer path never calls it again after this."
            )
            failed += 1

    logger.info(f"Done. Converted {converted}, skipped {skipped}, failed {failed}.")
    if converted:
        logger.info(
            "Set synthesis.engine to 'neural_wavetable' in config.yaml to "
            "start using these instead of the plain formant synthesis."
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Offline vocable bank builder.', formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8000",
                         help="Main app server URL (check the port your server.py actually runs on)")
    parser.add_argument("--voice-index", type=int, default=0, help="Which trained voice to use")
    parser.add_argument("--force", action="store_true", help="Reconvert files that already have output")
    args = parser.parse_args()
    build(args.server, args.voice_index, args.force)
