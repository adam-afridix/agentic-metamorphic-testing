"""Sequential loader for the labeled VisDrone DET test-dev split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck",
    "tricycle", "awning-tricycle", "bus", "motor",
]


@dataclass
class TestImage:
    image_id: str
    image_path: Path
    width: int
    height: int
    instances: list[dict]


def find_test_dev_root(dataset_root: Path) -> Path:
    """Resolve either the split directory or the downloaded archive layout."""
    candidates = [dataset_root]
    candidates.extend(dataset_root.glob("**/VisDrone2019-DET-test-dev"))
    for candidate in candidates:
        if (candidate / "images").is_dir() and (candidate / "labels").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find test-dev images/ and labels/ under {dataset_root}"
    )


def read_annotations(label_path: Path, image_id: str) -> list[dict]:
    instances = []
    for index, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"Bad YOLO label at {label_path}:{index + 1}")
        class_id = int(parts[0])
        if not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError(f"Invalid VisDrone class id {class_id} in {label_path}")
        instances.append({
            "instance_ref": f"{image_id}:{index}",
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "box_xywh_norm": list(map(float, parts[1:])),
        })
    return instances


def iter_test_images(dataset_root: Path):
    root = find_test_dev_root(dataset_root)
    image_dir, label_dir = root / "images", root / "labels"
    for image_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing test-dev label file for {image_path.name}")
        with Image.open(image_path) as image:
            width, height = image.size
        yield TestImage(image_path.stem, image_path, width, height, read_annotations(label_path, image_path.stem))

