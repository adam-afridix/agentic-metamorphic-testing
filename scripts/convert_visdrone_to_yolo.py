"""Convert VisDrone DET annotations to YOLO detection-label files.

Read-only dry run is the default. Pass --write to create a new `labels`
directory beside each split's `images` and `annotations` directories. Original
images and VisDrone annotation files are never changed. Existing outputs cause
the conversion to stop rather than overwrite them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - depends on the local environment
    raise SystemExit("Pillow is required. Install it with: python -m pip install Pillow") from exc


CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
SPLITS = ("train", "val", "test-dev")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class ConversionError(Exception):
    """Raised when source data is ambiguous, malformed, or unsafe to write."""


def locate_split(dataset_root: Path, split: str) -> Path:
    """Find the split's directory containing sibling images/annotations dirs."""
    name = f"VisDrone2019-DET-{split}"
    candidates = [
        dataset_root / "versions" / "1" / name / name,
        dataset_root / name / name,
        dataset_root / name,
    ]
    matches = [
        path.resolve()
        for path in candidates
        if (path / "images").is_dir() and (path / "annotations").is_dir()
    ]
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        if not matches:
            raise ConversionError(
                f"Could not locate {name}/images and {name}/annotations under {dataset_root}"
            )
        raise ConversionError(
            f"Found more than one possible {name} directory: "
            + ", ".join(map(str, matches))
        )
    return matches[0]


def parse_annotation_file(path: Path, image_size: tuple[int, int]) -> tuple[str, Counter, Counter]:
    """Validate VisDrone rows and return YOLO labels plus row counters.

    VisDrone DET fields are left, top, width, height, score, category,
    truncation, occlusion. YOLO labels are class_id, normalized center_x,
    center_y, width, height.
    """
    image_width, image_height = image_size
    output_rows: list[str] = []
    class_counts: Counter = Counter()
    skipped: Counter = Counter()

    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ConversionError(f"Cannot read annotation file {path}: {exc}") from exc

    for line_number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        values = [part.strip() for part in line.split(",")]
        # Some exported annotation files have one harmless trailing comma.
        if len(values) == 9 and values[-1] == "":
            values.pop()
        if len(values) != 8:
            raise ConversionError(
                f"{path}:{line_number}: expected 8 comma-separated fields, found {len(values)}"
            )
        try:
            left, top, width, height = map(float, values[:4])
            score = float(values[4])
            category_value = float(values[5])
            truncation_value = float(values[6])
            occlusion_value = float(values[7])
        except ValueError as exc:
            raise ConversionError(f"{path}:{line_number}: non-numeric field") from exc

        numbers = (left, top, width, height, score, category_value,
                   truncation_value, occlusion_value)
        if not all(math.isfinite(value) for value in numbers):
            raise ConversionError(f"{path}:{line_number}: non-finite value")
        if category_value != int(category_value):
            raise ConversionError(f"{path}:{line_number}: category ID must be an integer")
        if score not in (0, 1):
            raise ConversionError(
                f"{path}:{line_number}: expected ground-truth score 0 or 1, got {score}"
            )
        if truncation_value not in (0, 1) or occlusion_value not in (0, 1, 2):
            raise ConversionError(f"{path}:{line_number}: invalid truncation/occlusion value")
        category = int(category_value)
        if score == 0:
            skipped["score_zero_ignored"] += 1
            continue
        if category == 0:
            skipped["category_0_ignored_region"] += 1
            continue
        if category == 11:
            skipped["category_11_others"] += 1
            continue
        if category not in range(1, 11):
            raise ConversionError(f"{path}:{line_number}: unsupported category ID {category}")

        # Ignore-category rows can legitimately use placeholder or zero-sized
        # boxes. Validate geometry only for evaluated object instances.
        if left < 0 or top < 0 or width <= 0 or height <= 0:
            skipped["invalid_evaluated_box"] += 1
            continue
        if left + width > image_width + 1e-6 or top + height > image_height + 1e-6:
            skipped["evaluated_box_outside_image"] += 1
            continue

        model_class = category - 1
        center_x = (left + width / 2) / image_width
        center_y = (top + height / 2) / image_height
        norm_width = width / image_width
        norm_height = height / image_height
        output_rows.append(
            f"{model_class} {center_x:.6f} {center_y:.6f} "
            f"{norm_width:.6f} {norm_height:.6f}"
        )
        class_counts[model_class] += 1

    return "\n".join(output_rows) + ("\n" if output_rows else ""), class_counts, skipped


def inspect_split(split: str, split_root: Path) -> dict:
    images_dir = split_root / "images"
    annotations_dir = split_root / "annotations"
    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    annotations = {path.stem: path for path in annotations_dir.glob("*.txt") if path.is_file()}
    image_stems = [path.stem for path in images]
    duplicates = sorted(stem for stem, count in Counter(image_stems).items() if count > 1)
    if duplicates:
        raise ConversionError(f"{split}: duplicate image stems: {duplicates[:5]}")

    missing_annotations = sorted(set(image_stems) - set(annotations))
    orphan_annotations = sorted(set(annotations) - set(image_stems))
    if missing_annotations or orphan_annotations:
        raise ConversionError(
            f"{split}: image/annotation mismatch; missing annotations={len(missing_annotations)}, "
            f"annotations without images={len(orphan_annotations)}"
        )
    if not images:
        raise ConversionError(f"{split}: no images found in {images_dir}")

    labels: dict[str, str] = {}
    class_counts: Counter = Counter()
    skipped: Counter = Counter()
    total_rows = 0
    for image_path in images:
        try:
            with Image.open(image_path) as image:
                size = image.size
                image.verify()
        except Exception as exc:
            raise ConversionError(f"Cannot read image {image_path}: {exc}") from exc
        label_text, image_classes, image_skips = parse_annotation_file(
            annotations[image_path.stem], size
        )
        labels[f"{image_path.stem}.txt"] = label_text
        class_counts.update(image_classes)
        skipped.update(image_skips)
        total_rows += sum(image_classes.values()) + sum(image_skips.values())

    return {
        "split": split,
        "root": split_root,
        "image_count": len(images),
        "annotation_count": len(annotations),
        "input_rows": total_rows,
        "labels": labels,
        "class_counts": class_counts,
        "skipped": skipped,
    }


def yaml_quote(value: str) -> str:
    return json.dumps(value.replace("\\", "/"), ensure_ascii=False)


def build_yaml(dataset_root: Path, split_roots: dict[str, Path]) -> str:
    lines = [
        "# Generated by convert_visdrone_to_yolo.py; VisDrone images/annotations are preserved.",
        f"path: {yaml_quote(str(dataset_root))}",
    ]
    for split in SPLITS:
        relative = split_roots[split].relative_to(dataset_root).as_posix()
        key = "test" if split == "test-dev" else split
        lines.append(f"{key}: {yaml_quote(f'{relative}/images')}")
    lines += ["names:"]
    lines += [f"  {index}: {name}" for index, name in enumerate(CLASSES)]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[1] / "visdrone-dataset (kushagrapanfya)"
    parser.add_argument("--dataset-dir", type=Path, default=default_root,
                        help=f"dataset package root (default: {default_root})")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true",
                      help="write YOLO labels, YAML, and a conversion report; default is read-only")
    mode.add_argument("--dry-run", action="store_true",
                      help="validate and report without writing (the default)")
    args = parser.parse_args()

    dataset_root = args.dataset_dir.expanduser().resolve()
    if not dataset_root.is_dir():
        raise ConversionError(f"Dataset directory does not exist: {dataset_root}")

    split_roots = {split: locate_split(dataset_root, split) for split in SPLITS}
    planned_outputs = [root / "labels" for root in split_roots.values()]
    planned_outputs += [dataset_root / "VisDrone-yolo.yaml", dataset_root / "conversion-report.json"]
    if args.write:
        existing = [path for path in planned_outputs if path.exists()]
        if existing:
            raise ConversionError(
                "Refusing to overwrite existing output(s): " + ", ".join(map(str, existing))
            )

    inspected = [inspect_split(split, split_roots[split]) for split in SPLITS]
    summary = {
        "dataset_root": str(dataset_root),
        "format": "YOLO detection: class_id center_x center_y width height (normalized)",
        "class_mapping": {str(index): name for index, name in enumerate(CLASSES)},
        "splits": [
            {
                "split": item["split"],
                "images": item["image_count"],
                "annotation_files": item["annotation_count"],
                "annotation_rows": item["input_rows"],
                "converted_objects": sum(item["class_counts"].values()),
                "objects_by_model_class_id": {
                    str(index): item["class_counts"].get(index, 0) for index in range(10)
                },
                "skipped_rows": dict(item["skipped"]),
            }
            for item in inspected
        ],
        "writes_enabled": bool(args.write),
    }

    if not args.write:
        print(json.dumps(summary, indent=2))
        print("Dry run only: no files were written. Re-run with --write to convert.")
        return 0

    stage_root = Path(tempfile.mkdtemp(prefix=".visdrone-yolo-stage-", dir=dataset_root))
    published: list[Path] = []
    try:
        for item in inspected:
            staged_labels = stage_root / item["split"] / "labels"
            staged_labels.mkdir(parents=True)
            for filename, content in item["labels"].items():
                (staged_labels / filename).write_text(content, encoding="utf-8", newline="\n")

        staged_yaml = stage_root / "VisDrone-yolo.yaml"
        staged_yaml.write_text(build_yaml(dataset_root, split_roots), encoding="utf-8", newline="\n")
        summary["writes_enabled"] = True
        staged_report = stage_root / "conversion-report.json"
        staged_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

        for item in inspected:
            destination = item["root"] / "labels"
            if destination.exists():
                raise ConversionError(f"Output appeared during conversion; refusing to overwrite: {destination}")
            os.rename(stage_root / item["split"] / "labels", destination)
            published.append(destination)
        for filename in ("VisDrone-yolo.yaml", "conversion-report.json"):
            destination = dataset_root / filename
            if destination.exists():
                raise ConversionError(f"Output appeared during conversion; refusing to overwrite: {destination}")
            os.rename(stage_root / filename, destination)
            published.append(destination)
    except Exception:
        for path in reversed(published):
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        raise
    finally:
        if stage_root.exists():
            shutil.rmtree(stage_root)

    print(json.dumps(summary, indent=2))
    print(f"Created YOLO labels and config under {dataset_root}; original annotations were preserved.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConversionError as exc:
        print(f"Conversion stopped safely: {exc}", file=sys.stderr)
        raise SystemExit(2)
