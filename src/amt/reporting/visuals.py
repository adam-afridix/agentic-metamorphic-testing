"""Pictures for the report: detections drawn on photos, and before/after evidence for one MR execution.

The executor is not modified. `trace_execution` runs it with a recording detector, so the verdict
comes from the real executor and the pictures show exactly the detections it compared.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

import cv2
import numpy as np

from amt.core.executor import MIN_VISIBLE, greedy_match
from amt.core.schemas import Detection, ExecutionResult, GroundTruthBox, MetamorphicRelation
from amt.core.transforms import apply_transform

from .events import Image

# BGR colours per VisDrone class id (1-10), chosen to be easy to tell apart on aerial photos.
CLASS_COLORS = {
    1: (60, 76, 231), 2: (113, 204, 46), 3: (219, 152, 52), 4: (15, 196, 241), 5: (182, 89, 155),
    6: (34, 126, 230), 7: (156, 188, 26), 8: (173, 68, 142), 9: (94, 73, 52), 10: (96, 174, 39),
}
MATCHED, MISSED, EXTRA = (60, 180, 60), (50, 50, 230), (0, 140, 255)  # green, red, orange (BGR)
GROUND_TRUTH = (255, 255, 255)


def to_data_uri(image_bgr: np.ndarray, max_width: int = 620, quality: int = 72) -> str:
    h, w = image_bgr.shape[:2]
    if w > max_width:
        image_bgr = cv2.resize(image_bgr, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _thickness(image: np.ndarray) -> int:
    return max(2, round(max(image.shape[:2]) / 420))


def draw_boxes(image: np.ndarray, boxes, colors, thickness: int | None = None) -> np.ndarray:
    """Return a copy of the image with the xyxy boxes drawn; `colors` is one BGR colour or one per box."""
    out = image.copy()
    t = thickness or _thickness(image)
    for i, b in enumerate(boxes):
        c = colors if isinstance(colors, tuple) else colors[i]
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, t)
    return out


def draw_detections(image: np.ndarray, dets: list[Detection]) -> np.ndarray:
    return draw_boxes(image, [d.box for d in dets], [CLASS_COLORS.get(d.cls, (200, 200, 200)) for d in dets])


def draw_ground_truth(image: np.ndarray, gts: list[GroundTruthBox]) -> np.ndarray:
    kept = [g for g in gts if 1 <= g.cls <= 10]
    return draw_boxes(image, [g.box for g in kept], [CLASS_COLORS.get(g.cls, GROUND_TRUTH) for g in kept], thickness=max(1, _thickness(image) - 1))


@dataclass
class Call:
    image: np.ndarray
    detections: list[Detection]


class RecordingDetector:
    """Passes calls through to a detector and remembers each (image, detections) pair."""

    def __init__(self, detector):
        self.detector = detector
        self.calls: list[Call] = []

    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        dets = self.detector.predict(image_bgr)
        self.calls.append(Call(image_bgr, dets))
        return dets


@dataclass
class Trace:
    result: ExecutionResult
    followup_image: np.ndarray
    source_dets: list[Detection]
    followup_dets: list[Detection]
    expected_boxes: np.ndarray  # source detections carried into the follow-up image
    matched: list[tuple[int, int]] = field(default_factory=list)  # (index into expected, index into followup)
    missed: list[int] = field(default_factory=list)  # expected objects YOLO did not find after the change
    extra: list[int] = field(default_factory=list)  # follow-up detections with no counterpart


def _restrict(mr: MetamorphicRelation) -> list[int] | None:
    cmp_ = mr.relation.compare
    if cmp_.restrict_to_classes is not None:
        return cmp_.restrict_to_classes
    return mr.applicability.target_classes if isinstance(mr.applicability.target_classes, list) else None


def trace_execution(mr: MetamorphicRelation, image_bgr: np.ndarray, detector, params: dict | None = None, image_id: str = "") -> Trace:
    from amt.core.executor import execute_mr

    rec = RecordingDetector(detector)
    result = execute_mr(mr, image_bgr, rec, image_id, params)
    if len(rec.calls) != 2:
        raise RuntimeError(f"expected two detector calls, got {len(rec.calls)}")
    (src_call, fol_call) = rec.calls
    restrict = _restrict(mr)
    keep = lambda dets: dets if restrict is None else [d for d in dets if d.cls in restrict]  # noqa: E731
    src, fol = keep(src_call.detections), keep(fol_call.detections)

    merged = {**mr.transform.params, **(params or {})}
    box_map = apply_transform(mr.transform.type, image_bgr, merged).box_map
    s_boxes = np.array([d.box for d in src], dtype=float).reshape(-1, 4)
    expected = box_map(s_boxes) if mr.transform.affects_boxes else s_boxes.copy()
    h, w = fol_call.image.shape[:2]
    area = np.clip(expected[:, 2] - expected[:, 0], 0, None) * np.clip(expected[:, 3] - expected[:, 1], 0, None)
    clipped = expected.copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, w)
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, h)
    carea = np.clip(clipped[:, 2] - clipped[:, 0], 0, None) * np.clip(clipped[:, 3] - clipped[:, 1], 0, None)
    visible = (area > 0) & (carea / np.maximum(area, 1e-9) >= MIN_VISIBLE)
    expected, s_cls = clipped[visible], np.array([d.cls for d in src], dtype=int)[visible]

    f_boxes = np.array([d.box for d in fol], dtype=float).reshape(-1, 4)
    f_cls = np.array([d.cls for d in fol], dtype=int)
    cmp_ = mr.relation.compare
    pairs = greedy_match(expected, s_cls, f_boxes, f_cls, cmp_.match_iou_threshold, cmp_.class_must_match) if len(expected) else []
    matched_e, matched_f = {i for i, _ in pairs}, {j for _, j in pairs}
    return Trace(
        result, fol_call.image, src, fol, expected, pairs,
        [i for i in range(len(expected)) if i not in matched_e], [j for j in range(len(fol)) if j not in matched_f],
    )


def execution_images(trace: Trace, original: np.ndarray, gts: list[GroundTruthBox] | None = None) -> list[Image]:
    """Original with detections, changed photo with agreement colouring, and (optionally) the real labels."""
    images = [Image(
        f"Original photo: YOLO finds {len(trace.source_dets)} object(s)",
        to_data_uri(draw_detections(original, trace.source_dets)),
        "Box colour shows the class YOLO assigned.",
    )]
    boxes, colors = [], []
    for i, j in trace.matched:
        boxes.append(trace.followup_dets[j].box)
        colors.append(MATCHED)
    for i in trace.missed:
        boxes.append(trace.expected_boxes[i])
        colors.append(MISSED)
    for j in trace.extra:
        boxes.append(trace.followup_dets[j].box)
        colors.append(EXTRA)
    images.append(Image(
        f"Changed photo: {len(trace.matched)} agree, {len(trace.missed)} missed, {len(trace.extra)} new",
        to_data_uri(draw_boxes(trace.followup_image, boxes, colors)),
        "Green: YOLO found it again where expected. Red: expected here, but YOLO did not find it. Orange: found, but nothing was expected there.",
    ))
    if gts is not None:
        real = [g for g in gts if 1 <= g.cls <= 10]
        images.append(Image(
            f"What is really there: {len(real)} labelled object(s)",
            to_data_uri(draw_ground_truth(original, gts)),
            "VisDrone's own labels, for reference only. The MR test never uses them.",
        ))
    return images


def detection_images(original: np.ndarray, dets: list[Detection], gts: list[GroundTruthBox] | None = None) -> list[Image]:
    images = [Image(f"YOLO finds {len(dets)} object(s)", to_data_uri(draw_detections(original, dets)), "Box colour shows the class YOLO assigned.")]
    if gts is not None:
        real = [g for g in gts if 1 <= g.cls <= 10]
        images.append(Image(f"VisDrone labels: {len(real)} object(s)", to_data_uri(draw_ground_truth(original, gts)), "What is really there."))
    return images
