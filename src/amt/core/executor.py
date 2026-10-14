"""Execute one MR on one source image and report whether the relation was violated.

Flow: detect on source -> transform -> detect on follow-up -> map source detections into the
follow-up frame -> match by IoU/class -> compare against the MR's threshold.
No ground truth is used; the MR is the oracle.
"""
from __future__ import annotations

import numpy as np

from .detector import DetectorLike
from .schemas import Detection, ExecutionResult, MetamorphicRelation
from .transforms import apply_transform

MIN_VISIBLE = 0.5  # mapped source boxes with less than this fraction inside the image are ignored


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def greedy_match(
    src_boxes, src_cls, fol_boxes, fol_cls, iou_thr: float, class_must_match: bool
) -> list[tuple[int, int]]:
    """One-to-one matching, highest IoU first."""
    iou = iou_matrix(src_boxes, fol_boxes)
    if class_must_match and iou.size:
        iou = iou * (src_cls[:, None] == fol_cls[None, :])
    pairs = []
    used_s, used_f = set(), set()
    for flat in np.argsort(-iou, axis=None):
        i, j = divmod(int(flat), iou.shape[1])
        if iou[i, j] < iou_thr:
            break
        if i in used_s or j in used_f:
            continue
        used_s.add(i)
        used_f.add(j)
        pairs.append((i, j))
    return pairs


def _arrays(dets: list[Detection]) -> tuple[np.ndarray, np.ndarray]:
    if not dets:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    return np.array([d.box for d in dets], dtype=float), np.array([d.cls for d in dets], dtype=int)


def _clip_and_filter(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    """Return a boolean keep-mask and clip boxes in place."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)
    area = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    clipped = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return (area > 0) & (clipped / np.maximum(area, 1e-9) >= MIN_VISIBLE)


def _check_params(mr: MetamorphicRelation, params: dict) -> None:
    space = mr.transform.param_space
    if not space:
        return
    for k, v in params.items():
        if k in space and v not in space[k]:
            raise ValueError(f"{mr.mr_id}: {k}={v} is not in param_space {space[k]}")


def execute_mr(
    mr: MetamorphicRelation,
    image_bgr: np.ndarray,
    detector: DetectorLike,
    image_id: str = "",
    params: dict | None = None,
) -> ExecutionResult:
    params = {**mr.transform.params, **(params or {})}
    _check_params(mr, params)
    cmp_ = mr.relation.compare
    restrict = cmp_.restrict_to_classes
    if restrict is None and isinstance(mr.applicability.target_classes, list):
        restrict = mr.applicability.target_classes

    def keep_classes(dets: list[Detection]) -> list[Detection]:
        return dets if restrict is None else [d for d in dets if d.cls in restrict]

    src = keep_classes(detector.predict(image_bgr))
    out = apply_transform(mr.transform.type, image_bgr, params)
    fol = keep_classes(detector.predict(out.image))

    h, w = out.image.shape[:2]
    s_boxes, s_cls = _arrays(src)
    f_boxes, f_cls = _arrays(fol)
    mapped = out.box_map(s_boxes) if mr.transform.affects_boxes else s_boxes.copy()
    keep = _clip_and_filter(mapped, w, h)
    mapped, s_cls_k = mapped[keep], s_cls[keep]

    use_recall = mr.relation.type == "subset_preserving"
    threshold = (cmp_.min_recall_of_source if use_recall else cmp_.min_f1_agreement)
    if threshold is None:
        threshold = cmp_.min_f1_agreement if cmp_.min_f1_agreement is not None else cmp_.min_recall_of_source
    metric_name = "recall_of_source" if use_recall else "f1_agreement"

    base = dict(
        mr_id=mr.mr_id, params=params, image_id=image_id, metric_name=metric_name,
        n_source=len(mapped), n_followup=len(fol),
    )
    if len(mapped) == 0:
        return ExecutionResult(
            **base, applicable=False, violation=False, metric_value=None,
            evidence={"reason": "no source detections to compare"},
        )

    pairs = greedy_match(mapped, s_cls_k, f_boxes, f_cls, cmp_.match_iou_threshold, cmp_.class_must_match)
    tp = len(pairs)
    recall = tp / len(mapped)
    precision = tp / len(f_boxes) if len(f_boxes) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    value = recall if use_recall else f1
    return ExecutionResult(
        **base, applicable=True, violation=bool(value < threshold), metric_value=float(value),
        evidence={
            "threshold": threshold, "tp": tp, "fn": len(mapped) - tp, "fp": len(f_boxes) - tp,
            "precision": precision, "recall": recall, "f1": f1,
        },
    )
