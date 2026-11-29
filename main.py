#!/usr/bin/env python3
"""Describe VisDrone test images, retrieve MR references, and generate candidates."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from amt.mr_generation.ollama_generation import OllamaStages
from amt.mr_generation.prompt_builder import image_context
from amt.mr_generation.records import GenerationResult
from amt.mr_generation.reference_documents import load_references
from amt.mr_generation.visdrone_test_loader import iter_test_images


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("text", "vision"), default="vision",
                        help="vision describes images before retrieval; text uses annotations only")
    parser.add_argument("--strategy", choices=("single", "ensemble"),
                        help="generate with one model or three independent models")
    parser.add_argument("--model", help="text-only Ollama model tag for single-model generation")
    parser.add_argument("--limit", type=int, help="process at most this many new images")
    parser.add_argument("--output", type=Path, help="override the JSONL candidate output path")
    parser.add_argument("--overwrite", action="store_true", help="replace the output file")
    args = parser.parse_args()

    import yaml
    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["mr_generation"]
    strategy = args.strategy or ("single" if args.model or args.mode == "text" else settings["strategy"])
    ensemble = strategy == "ensemble"
    if ensemble and (args.mode != "vision" or args.model):
        parser.error("ensemble requires vision mode and uses the model list in config.yaml")
    text_model = args.model or settings["model_modes"]["text"]["model"]
    vision_model = settings["model_modes"]["vision"]["model"]
    generation_settings = settings["ensemble"] if ensemble else settings
    dataset_root = PROJECT_ROOT / settings["dataset_root"]
    output_path = args.output or (PROJECT_ROOT / generation_settings["output_jsonl"])
    refs = load_references(PROJECT_ROOT)
    include_image = args.mode == "vision"
    generator_tags = generation_settings["models"] if ensemble else [text_model]
    if ensemble and (len(generator_tags) != 3 or len(set(generator_tags)) != 3):
        parser.error("configure exactly three distinct models for the ensemble")
    if vision_model in generator_tags:
        parser.error("configure text-only models for MR generation; the vision model handles image analysis")
    connection = {"host": settings["ollama_host"], "timeout_s": settings["timeout_s"],
                  "num_ctx": settings["num_ctx"]}
    try:
        analysis = OllamaStages(model=vision_model if include_image else text_model, **connection)
        generators = [OllamaStages(model=tag, **connection) for tag in generator_tags]
    except ValueError as exc:
        parser.error(str(exc))

    if args.limit != 0:
        try:
            analysis.check_models_available([analysis.model, *generator_tags])
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if output_path.exists() and not args.overwrite:
        with output_path.open(encoding="utf-8") as previous:
            for line in previous:
                try:
                    record = json.loads(line)
                    if record.get("status") == "accepted":
                        existing.add(record["image_id"])
                except (ValueError, KeyError):
                    continue

    attempted = accepted = errors = skipped = 0
    with output_path.open("w" if args.overwrite else "a", encoding="utf-8") as output:
        for image in iter_test_images(dataset_root):
            if image.image_id in existing:
                skipped += 1
                continue
            if args.limit is not None and attempted >= args.limit:
                break
            attempted += 1

            try:
                context = image_context(image)
                scene = None
                encoded_image = None
                if include_image:
                    encoded_image = base64.b64encode(image.image_path.read_bytes()).decode("ascii")
                    scene = analysis.describe_scene(image, context, encoded_image)
                    context = f"{context}\n\nVLM SCENE DESCRIPTION:\n{scene.model_dump_json()}"

                selected_entries = analysis.retrieve_mrs(context, refs, encoded_image, release_model=ensemble)
                candidates = []
                candidate_models = {} if ensemble else None
                for generator in generators:
                    proposals = generator.generate_candidates(
                        image, context, refs, selected_entries,
                        single_candidate=ensemble, release_model=ensemble,
                    )
                    for candidate in proposals:
                        if candidate_models is not None:
                            candidate_id = str(len(candidates) + 1)
                            candidate = candidate.model_copy(update={"mr_id": candidate_id})
                            candidate_models[candidate_id] = generator.model
                        candidates.append(candidate)
                result = GenerationResult(
                    image_id=image.image_id, candidates=candidates, candidate_models=candidate_models,
                    scene_description=scene, retrieved_mr_ids=list(selected_entries),
                )
                record = {"status": "accepted", **result.model_dump(exclude_none=True)}
                accepted += 1
            except Exception as exc:  # Keep per-image generation errors in the output.
                record = {"status": "error", "image_id": image.image_id,
                          "error_type": type(exc).__name__, "error": str(exc)}
                errors += 1
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()

    print({"attempted": attempted, "accepted": accepted, "errors": errors,
           "skipped_existing": skipped, "output": str(output_path)})
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
