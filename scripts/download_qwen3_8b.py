"""Download the Qwen3-8B model for local MR generation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


MODEL_ID = "Qwen/Qwen3-8B"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Qwen3-8B from Hugging Face")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/Qwen3-8B"),
        help="Directory where the model files will be stored",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Hugging Face branch, tag, or commit to download",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise SystemExit(
            "Missing dependency. Install it with: pip install huggingface_hub"
        ) from error

    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=MODEL_ID,
        revision=args.revision,
        local_dir=str(output_dir),
        token=os.getenv("HF_TOKEN"),
    )

    print(f"Downloaded {MODEL_ID} to {output_dir}")


if __name__ == "__main__":
    main()
