"""Download the rewriting model into models/both-t5.

The installers run this with `uv run python scripts/get_model.py`. It downloads
the model from Hugging Face and prints a short message instead of a traceback
if that fails.

  SECONDTHOUGHT_MODEL_REPO  the Hugging Face repo (default below)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

HF_REPO = os.getenv("SECONDTHOUGHT_MODEL_REPO", "SaiRahul5/secondthought-both-t5")
TARGET = Path(__file__).resolve().parents[1] / "models" / "both-t5"


def ready() -> bool:
    return (TARGET / "model.safetensors").is_file()


def main() -> int:
    if ready():
        print("    Found models/both-t5.")
        return 0
    print(f"    Downloading the model from Hugging Face ({HF_REPO}, about 240 MB)...", flush=True)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(HF_REPO, local_dir=TARGET,
                          allow_patterns=["*.json", "*.safetensors", "*.model"])
    except Exception as error:  # no internet, a missing repo...
        print(f"    Couldn't download it ({type(error).__name__}).")
    if ready():
        print("    Downloaded the model into models/both-t5.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
