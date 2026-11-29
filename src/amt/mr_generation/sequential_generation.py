"""Coordinates one-image-at-a-time generation and JSONL persistence."""

from __future__ import annotations

import json
from pathlib import Path

from .reference_documents import load_references
from .visdrone_test_loader import iter_test_images


def run_generation(*, project_root: Path, dataset_root: Path, output_path: Path,
                   generator, limit: int | None = None, overwrite: bool = False) -> dict:
    refs = load_references(project_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if output_path.exists() and not overwrite:
        for line in output_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                if record.get("status") == "accepted":
                    existing.add(record["image_id"])
            except (ValueError, KeyError):
                continue
    if overwrite:
        output_path.write_text("", encoding="utf-8")

    attempted = accepted = errors = skipped = 0
    with output_path.open("a", encoding="utf-8") as out:
        for image in iter_test_images(dataset_root):
            if image.image_id in existing:
                skipped += 1
                continue
            if limit is not None and attempted >= limit:
                break
            attempted += 1
            try:
                result = generator.generate(image, refs)
                record = {"status": "accepted", **result.model_dump(exclude_none=True)}
                accepted += 1
            except Exception as exc:  # Keep failures attributable to their image and continue.
                record = {"status": "error", "image_id": image.image_id,
                          "error_type": type(exc).__name__, "error": str(exc)}
                errors += 1
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
    return {"attempted": attempted, "accepted": accepted, "errors": errors,
            "skipped_existing": skipped, "output": str(output_path)}

