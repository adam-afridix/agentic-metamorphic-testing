"""Image context features for the contextual bandit.

Four features, as in the design doc: large-vehicle presence, object-size distribution,
border-object density and brightness. By default they come from YOLO detections, because that is
what is available for an unlabelled image at selection time. `context_from_annotations` computes
the same features from VisDrone ground truth, for debugging only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from amt.core.schemas import Detection, GroundTruthBox

FEATURE_NAMES = ("has_large_vehicles", "small_object_frac", "large_object_frac", "border_density", "brightness")

LARGE_VEHICLE_CLASSES = (5, 6, 9)  # van, truck, bus (VisDrone knowledge, class_groups.large_vehicles)
REF_SIDE = 640  # object sizes are measured as if the long image side were the detector input size
SMALL_PX = 32  # sqrt(area) below this is "small", at or above LARGE_PX is "large" (COCO convention)
LARGE_PX = 96
BORDER_MARGIN = 0.05  # a box within this fraction of an image side from the edge touches the border

# Thresholds that turn the continuous features into the words used for retrieval and eligibility.
# Brightness cut-offs sit at roughly the darkest and brightest quarter of VisDrone test-dev
# (median mean-grey 0.33), measured on the images alone.
DARK_BRIGHTNESS = 0.20
BRIGHT_BRIGHTNESS = 0.45
DENSE_OBJECTS = 30
SMALL_DOMINATES = 0.6
BORDER_HIGH = 0.25


@dataclass(frozen=True)
class ContextFeatures:
    has_large_vehicles: float  # 1.0 or 0.0
    small_object_frac: float
    medium_object_frac: float
    large_object_frac: float
    border_density: float
    brightness: float  # mean grey level in [0, 1]
    n_objects: int = 0
    classes_present: frozenset[int] = field(default_factory=frozenset)

    def vector(self) -> np.ndarray:
        """The bandit's context vector. Medium fraction is left out: the three fractions sum to 1."""
        return np.array(
            [self.has_large_vehicles, self.small_object_frac, self.large_object_frac, self.border_density, self.brightness]
        )

    @property
    def is_dark(self) -> bool:
        return self.brightness < DARK_BRIGHTNESS

    @property
    def is_dense(self) -> bool:
        return self.n_objects >= DENSE_OBJECTS

    def bucket(self) -> str:
        """Coarse label used to report selection frequency per context."""
        light = "dark" if self.is_dark else ("bright" if self.brightness >= BRIGHT_BRIGHTNESS else "dim")
        return f"{'large-vehicles' if self.has_large_vehicles else 'no-large-vehicles'}/{light}"

    def describe(self) -> str:
        """Plain-English description, used as the RAG query and shown to the LLM."""
        parts = []
        parts.append("large vehicles such as trucks and buses are present" if self.has_large_vehicles else "no large vehicles")
        if self.small_object_frac >= SMALL_DOMINATES:
            parts.append("mostly small objects")
        elif self.large_object_frac >= 0.3:
            parts.append("many large objects")
        else:
            parts.append("mixed object sizes")
        if self.is_dense:
            parts.append("a dense crowded scene")
        if self.border_density >= BORDER_HIGH:
            parts.append("many objects at the image border")
        if self.is_dark:
            parts.append("a dark low-light image")
        elif self.brightness >= BRIGHT_BRIGHTNESS:
            parts.append("a bright daytime image")
        return "Drone image with " + ", ".join(parts) + f" ({self.n_objects} objects)."

    def to_dict(self) -> dict:
        d = asdict(self)
        d["classes_present"] = sorted(self.classes_present)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ContextFeatures":
        return cls(**{**d, "classes_present": frozenset(d.get("classes_present", []))})


def _features(
    image_bgr: np.ndarray, boxes: list[tuple[float, float, float, float]], classes: list[int], large_classes
) -> ContextFeatures:
    h, w = image_bgr.shape[:2]
    brightness = float(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).mean() / 255.0)
    n = len(boxes)
    present = frozenset(classes)
    has_large = float(any(c in large_classes for c in classes))
    if n == 0:
        return ContextFeatures(has_large, 0.0, 0.0, 0.0, 0.0, brightness, 0, present)

    b = np.asarray(boxes, dtype=float)
    scale = REF_SIDE / max(h, w)
    size = np.sqrt(np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)) * scale
    small = float((size < SMALL_PX).mean())
    large = float((size >= LARGE_PX).mean())
    mx, my = BORDER_MARGIN * w, BORDER_MARGIN * h
    border = (b[:, 0] < mx) | (b[:, 2] > w - mx) | (b[:, 1] < my) | (b[:, 3] > h - my)
    return ContextFeatures(
        has_large, small, 1.0 - small - large, large, float(border.mean()), brightness, n, present
    )


def context_from_detections(
    image_bgr: np.ndarray, detections: list[Detection], large_classes=LARGE_VEHICLE_CLASSES
) -> ContextFeatures:
    return _features(image_bgr, [d.box for d in detections], [d.cls for d in detections], large_classes)


def context_from_annotations(
    image_bgr: np.ndarray, boxes: list[GroundTruthBox], large_classes=LARGE_VEHICLE_CLASSES
) -> ContextFeatures:
    """Debug option: the same features from ground truth. Classes 0 (ignored) and 11 (others) are dropped."""
    kept = [g for g in boxes if 1 <= g.cls <= 10]
    return _features(image_bgr, [g.box for g in kept], [g.cls for g in kept], large_classes)


class ContextExtractor:
    """Runs the detector on the source image and turns the detections into context features."""

    def __init__(self, detector, large_classes=LARGE_VEHICLE_CLASSES):
        self.detector = detector
        self.large_classes = large_classes

    def extract(self, image_bgr: np.ndarray) -> ContextFeatures:
        return context_from_detections(image_bgr, self.detector.predict(image_bgr), self.large_classes)
