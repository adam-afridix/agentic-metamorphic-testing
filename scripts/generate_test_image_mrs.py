#!/usr/bin/env python3
"""Generate 3-5 MR candidates for each image in VisDrone DET test-dev."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amt.mr_generation.ollama_qwen3_text import OllamaQwen3TextGenerator
from amt.mr_generation.ollama_qwen3_vl import OllamaQwen3VLGenerator
from amt.mr_generation.sequential_generation import run_generation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("text", "vision"), default="vision",
                        help="text uses YOLO annotation context only; vision sends image pixels to Qwen3-VL")
    parser.add_argument("--model", help="Ollama model tag (defaults from config.yaml)")
    parser.add_argument("--limit", type=int, help="process at most this many new images")
    parser.add_argument("--output", type=Path, help="override the JSONL candidate output path")
    parser.add_argument("--overwrite", action="store_true", help="replace the output file")
    args = parser.parse_args()

    import yaml
    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["mr_generation"]
    mode = settings["model_modes"][args.mode]
    model = args.model or mode["model"]
    generator_class = OllamaQwen3VLGenerator if args.mode == "vision" else OllamaQwen3TextGenerator
    generator = generator_class(
        host=settings["ollama_host"], model=model,
        timeout_s=settings["timeout_s"], num_ctx=settings["num_ctx"],
    )
    dataset_root = PROJECT_ROOT / settings["dataset_root"]
    output_path = args.output or (PROJECT_ROOT / settings["output_jsonl"])
    summary = run_generation(project_root=PROJECT_ROOT, dataset_root=dataset_root,
                             output_path=output_path, generator=generator,
                             limit=args.limit, overwrite=args.overwrite)
    print(summary)
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

