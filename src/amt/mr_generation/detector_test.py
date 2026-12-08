"""Run one local detector and compare its predictions on a validated pair."""

from pathlib import Path

from .model_io import model_call
from .visdrone_test_loader import CLASS_NAMES


class LocalDetector:
    def __init__(self, checkpoint: Path, settings: dict):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Local detector checkpoint is missing: {checkpoint}")
        from ultralytics import YOLO

        self.checkpoint = checkpoint
        self.model = YOLO(str(checkpoint), task="detect")
        self.options = {"device": settings["device"], "imgsz": settings["image_size"],
                        "conf": settings["confidence"], "iou": settings["nms_iou"], "verbose": False}

    def predict(self, source: Path, follow_up: Path) -> tuple[list, list, set]:
        with model_call("YOLO object detection", str(self.checkpoint), source=str(source.resolve()),
                        follow_up=str(follow_up.resolve()), settings=self.options) as call:
            if call is not None:
                call.inputs["source_image"] = call.copy_image("source", source)
                call.inputs["follow_up_image"] = call.copy_image("follow-up", follow_up)
            original, edited, names = self._predict(source, follow_up)
            if call is not None:
                call.output = {"source_predictions": original, "follow_up_predictions": edited,
                               "supported_classes": sorted(names)}
            return original, edited, names

    def _predict(self, source: Path, follow_up: Path) -> tuple[list, list, set]:
        results = self.model.predict([str(source), str(follow_up)], **self.options)
        predictions = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                raise ValueError("The checkpoint did not produce object detection boxes")
            predictions.append([
                {"class_name": result.names[int(category)], "confidence": confidence, "box_xyxy_norm": box}
                for category, confidence, box in zip(
                    boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.xyxyn.cpu().tolist())
            ])
        original, edited = predictions
        names = results[0].names
        return original, edited, set(names.values() if isinstance(names, dict) else names)


def corners(box: list) -> list[float]:
    x, y, width, height = box
    return [max(0, x - width / 2), max(0, y - height / 2),
            min(1, x + width / 2), min(1, y + height / 2)]


def overlap(a: list, b: list) -> float:
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if not intersection:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def match_boxes(annotations: dict, predictions: list, mapping: dict, threshold: float) -> dict:
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    refs = [ref for ref, item in annotations.items() if item["class_name"] in mapping]
    if not refs or not predictions:
        return {}
    scores = np.zeros((len(refs), len(predictions)))
    for row, ref in enumerate(refs):
        item = annotations[ref]
        expected_box = corners(item["box_xywh_norm"])
        for column, prediction in enumerate(predictions):
            if prediction["class_name"] == mapping[item["class_name"]]:
                iou = overlap(expected_box, prediction["box_xyxy_norm"])
                if iou >= threshold:
                    scores[row, column] = iou
    # First maximize valid matches, then maximize total IoU among those assignments.
    weights = scores + (scores > 0) * (min(scores.shape) + 1)
    rows, columns = linear_sum_assignment(-weights)
    return {refs[row]: {"prediction_index": int(column), "iou": float(scores[row, column])}
            for row, column in zip(rows, columns) if scores[row, column] > 0}


def reviewed_annotations(review: dict, source: dict, mr: dict) -> tuple[dict, set]:
    """Read independently reviewed boxes and explicit source-instance outcomes."""
    follow_up = {}
    for item in review["annotations"]:
        reference, name, box = (item[key] for key in ("instance_ref", "class_name", "box_xywh_norm"))
        x, y, width, height = box
        if (not isinstance(reference, str) or not reference or reference in follow_up or name not in CLASS_NAMES
                or not (0 < width <= 1 and 0 < height <= 1)
                or not (width / 2 - 1e-8 <= x <= 1 - width / 2 + 1e-8)
                or not (height / 2 - 1e-8 <= y <= 1 - height / 2 + 1e-8)):
            raise ValueError("Review contains an invalid or duplicate follow-up annotation")
        follow_up[reference] = item
    removed = set(review.get("removed_source_refs", []))
    excluded = set(review.get("excluded_source_refs", []))
    retained = source.keys() & follow_up.keys()
    if (retained | removed | excluded != source.keys()
            or removed & excluded or retained & (removed | excluded)
            or any(source[ref]["class_name"] != follow_up[ref]["class_name"] for ref in retained)):
        raise ValueError("Review must account for each source instance exactly once and preserve retained classes")

    added = follow_up.keys() - source.keys()
    params = mr["parameters"]
    operation = params["operation"]
    expected_removed = {params["target_ref"]} if operation in {"remove", "replace"} else set()
    expected_added = int(params["count"]) if operation in {"insert", "replace"} else 0
    if (removed != expected_removed or len(added) != expected_added
            or any(follow_up[ref]["class_name"] != params["class_name"] for ref in added)
            or (operation == "local_attribute_change" and params["target_ref"] not in retained)):
        raise ValueError("Reviewed instance changes do not match the selected MR")
    return follow_up, removed


def compare_pair(original: list, edited: list, names: set, image, mr: dict, edit: dict,
                 review: dict | None, settings: dict) -> dict:
    source = {item["instance_ref"]: item for item in image.instances}
    removed = set()
    if mr["type"] == "code_image":
        follow_up = {item["instance_ref"]: item for item in edit["annotations"] if item["box_xywh_norm"] is not None}
    elif review is None:
        return {"status": "inconclusive", "reason": "Independently reviewed follow-up annotations are needed"}
    else:
        try:
            follow_up, removed = reviewed_annotations(review, source, mr)
        except (KeyError, TypeError, ValueError) as exc:
            return {"status": "inconclusive", "reason": f"Invalid follow-up review: {exc}"}

    aliases = settings.get("class_aliases", {})
    mapping = {name: name if name in names else aliases.get(name) for name in CLASS_NAMES}
    mapping = {name: label for name, label in mapping.items() if label in names}
    threshold = settings["match_iou"]
    before = match_boxes(source, original, mapping, threshold)
    after = match_boxes(follow_up, edited, mapping, threshold)
    retained = source.keys() & follow_up.keys()
    added = follow_up.keys() - source.keys()
    clipped = {ref for ref, item in follow_up.items() if mr["type"] == "code_image" and item["status"] == "clipped"}
    tested_retained = (retained - clipped) & before.keys()
    missing = {ref for ref in added if follow_up[ref]["class_name"] in mapping and ref not in after}
    matched_edited = {match["prediction_index"] for match in after.values()}
    residual = {}
    unverifiable_identity = set()
    for ref in sorted(removed):
        item = source[ref]
        expected_class = mapping.get(item["class_name"])
        # Same-class replacement can verify the new object, but a class detector cannot distinguish identities.
        if any(mapping.get(follow_up[new]["class_name"]) == expected_class for new in added):
            unverifiable_identity.add(ref)
            continue
        hits = [index for index, prediction in enumerate(edited)
                if index not in matched_edited and prediction["class_name"] == expected_class
                and overlap(corners(item["box_xywh_norm"]), prediction["box_xyxy_norm"]) >= threshold]
        if hits:
            residual[ref] = hits
    tested_removed = removed & before.keys()
    supported_added = added - {ref for ref in added if follow_up[ref]["class_name"] not in mapping}
    untested_targets = (added - supported_added) | (removed - tested_removed) | unverifiable_identity
    if mr["parameters"]["operation"] == "local_attribute_change":
        untested_targets |= {mr["parameters"]["target_ref"]} - tested_retained
    lost = tested_retained - after.keys()
    if lost or missing or residual:
        status, reason = "potential_violation", "A checked MR expectation disagreed with detector predictions"
    elif untested_targets or not (tested_retained or supported_added or tested_removed):
        status, reason = "inconclusive", "The detector had insufficient class coverage or baseline evidence"
    else:
        status, reason = "satisfied", "All checked MR expectations held at the configured thresholds"
    return {"status": status, "reason": reason, "lost_instances": sorted(lost),
            "missed_added_instances": sorted(missing), "residual_removed_predictions": residual,
            "unverifiable_removed_identity": sorted(unverifiable_identity),
            "untested_targets": sorted(untested_targets), "retained_without_baseline_detection": sorted(retained - before.keys()),
            "recovered_instances": sorted((retained - clipped) & (after.keys() - before.keys())),
            "out_of_scope_source_instances": sorted((source.keys() - retained - removed) | clipped),
            "unmapped_classes": sorted({item["class_name"] for item in [*source.values(), *follow_up.values()]} - mapping.keys()),
            "source_matches": before, "follow_up_matches": after}


def compare_horizontal_flip(original: list, edited: list, names: set, image, mr: dict, edit: dict,
                            settings: dict) -> dict:
    """Check minimum labeled detection coverage and retention under a mirror transform."""
    result = compare_pair(original, edited, names, image, mr, edit, None, settings)
    eligible = {item["instance_ref"] for item in edit["annotations"]
                if item["status"] == "kept" and item["class_name"] not in result["unmapped_classes"]}
    source_hits = eligible & result["source_matches"].keys()
    follow_up_hits = eligible & result["follow_up_matches"].keys()
    result.update(oracle="horizontal_flip_detection_and_retention", minimum_detected_instances=1,
                  eligible_instance_count=len(eligible), source_detection_count=len(source_hits),
                  follow_up_detection_count=len(follow_up_hits))
    if not eligible:
        result.update(status="inconclusive", reason="No eligible annotation belongs to a class YOLO supports")
    elif not source_hits and not follow_up_hits:
        result.update(status="potential_violation", failure_check="minimum_detection_coverage",
                      reason="YOLO matched no eligible labeled object in either the source or its horizontal flip")
    elif not source_hits:
        result.update(status="potential_violation", failure_check="minimum_detection_coverage",
                      reason="YOLO matched no eligible labeled object in the source")
    elif not follow_up_hits:
        result.update(status="potential_violation", failure_check="minimum_detection_coverage",
                      reason="YOLO matched no eligible labeled object in the horizontal flip")
    elif result["lost_instances"]:
        result.update(failure_check="retention",
                      reason="The horizontal flip lost one or more previously matched labeled objects")
    else:
        result["reason"] = "YOLO matched eligible objects in both views and retained every source match after the flip"
    return result
