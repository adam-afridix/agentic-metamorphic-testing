"""VisDrone2019-DET loader.

Layout (verified on VisDrone2019-DET-test-dev): images/*.jpg and annotations/*.txt with matching stems.
Annotation line: x,y,w,h,score,category,truncation,occlusion
  category 0 = ignored region, 1-10 = classes, 11 = others. score 0 means the box is ignored in evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .schemas import GroundTruthBox

CLASS_NAMES = {
    0: "ignored",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}


def parse_annotation_file(path: str | Path, keep_ignored: bool = False) -> list[GroundTruthBox]:
    """Parse one annotation file into boxes in xyxy pixel coordinates."""
    boxes: list[GroundTruthBox] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 8:
                raise ValueError(f"{path}:{lineno}: expected 8 fields, got {len(parts)}")
            x, y, w, h, score, cat, trunc, occ = (int(p) for p in parts)
            if not keep_ignored and (score == 0 or cat == 0):
                continue
            boxes.append(
                GroundTruthBox(box=(x, y, x + w, y + h), cls=cat, truncation=trunc, occlusion=occ)
            )
    return boxes


@dataclass(frozen=True)
class Sample:
    image_id: str
    image_path: Path
    annotation_path: Path


class VisDroneDataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        img_dir, ann_dir = self.root / "images", self.root / "annotations"
        if not img_dir.is_dir() or not ann_dir.is_dir():
            raise FileNotFoundError(f"{self.root} must contain images/ and annotations/")
        images = {p.stem: p for p in img_dir.glob("*.jpg")}
        anns = {p.stem: p for p in ann_dir.glob("*.txt")}
        missing = sorted(set(images) ^ set(anns))
        if missing:
            raise ValueError(f"{len(missing)} images/annotations without a pair, e.g. {missing[:3]}")
        self.samples = [Sample(k, images[k], anns[k]) for k in sorted(images)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Sample:
        return self.samples[i]

    def ids(self) -> list[str]:
        return [s.image_id for s in self.samples]

    def get(self, image_id: str) -> Sample:
        for s in self.samples:
            if s.image_id == image_id:
                return s
        raise KeyError(image_id)

    @staticmethod
    def load_image(sample: Sample) -> np.ndarray:
        """BGR uint8 array."""
        img = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"cannot read {sample.image_path}")
        return img

    @staticmethod
    def load_annotations(sample: Sample, keep_ignored: bool = False) -> list[GroundTruthBox]:
        return parse_annotation_file(sample.annotation_path, keep_ignored)
