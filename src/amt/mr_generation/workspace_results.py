"""Build evidence and export bundles from published detector records."""

import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .visdrone_test_loader import CLASS_NAMES


CONCLUSIVE = {"satisfied", "potential_violation", "violated"}


def finite_box(box):
    return isinstance(box, list) and len(box) == 4 and all(
        type(value) in (int, float) and isfinite(value) for value in box
    )


def yolo_labels(annotations):
    """Serialize checked labels, including valid empty label files."""
    if annotations is None:
        return None
    lines = []
    for item in annotations:
        box = item.get("box_xywh_norm")
        if box is None and item.get("status") == "outside":
            continue
        class_name = item.get("class_name")
        class_id = item.get("class_id")
        if class_id is None and class_name in CLASS_NAMES:
            class_id = CLASS_NAMES.index(class_name)
        if (type(class_id) is not int or not 0 <= class_id < len(CLASS_NAMES)
                or class_name != CLASS_NAMES[class_id] or not finite_box(box)):
            return None
        x, y, width, height = box
        if min(width, height) <= 0 or min(x - width / 2, y - height / 2) < -1e-5 or max(
                x + width / 2, y + height / 2) > 1 + 1e-5:
            return None
        lines.append(f"{class_id} " + " ".join(f"{value:.8f}" for value in box))
    return "".join(line + "\n" for line in lines)


def matched_confidence(matches, predictions, ref):
    index = (matches.get(ref) or {}).get("prediction_index")
    if type(index) is int and 0 <= index < len(predictions):
        value = predictions[index].get("confidence")
        if type(value) in (int, float) and isfinite(value):
            return value
    return None


def summarize_case(case, detector, mr, source, follow_up, image_size=None):
    operation = (mr.get("parameters") or {}).get("operation") or detector.get("mr_type") or "unknown"
    fallback = detector.get("test_route") == "horizontal_flip_fallback"
    before = detector.get("source_matches")
    after = detector.get("follow_up_matches") or {}
    before_predictions, after_predictions = (detector.get(key) or []
                                              for key in ("source_predictions", "follow_up_predictions"))
    retained = {item["instance_ref"]: item["box_xywh_norm"] for item in (follow_up or [])
                if finite_box(item.get("box_xywh_norm"))}
    lost = set(detector.get("lost_instances", []))
    outside = set(detector.get("out_of_scope_source_instances", []))
    unmapped = set(detector.get("unmapped_classes", []))
    conclusive = detector.get("status") in CONCLUSIVE
    objects = []
    for item in source if isinstance(before, dict) else ():
        if item["class_name"] in unmapped or not finite_box(item["box_xywh_norm"]):
            continue
        ref = item["instance_ref"]
        detected = ref in before
        follow_box = retained.get(ref)
        small = bool(image_size and min(item["box_xywh_norm"][2] * image_size[0],
                                       item["box_xywh_norm"][3] * image_size[1]) < 16)
        objects.append({"id": ref, "className": item["class_name"], "source": item["box_xywh_norm"],
                        "followUp": follow_box, "matched": detected, "followMatched": ref in after,
                        "sourceConfidence": matched_confidence(before, before_predictions, ref),
                        "followUpConfidence": matched_confidence(after, after_predictions, ref),
                        "eligible": conclusive and detected and follow_box is not None and ref not in outside,
                        "lost": conclusive and detected and ref in lost and follow_box is not None and ref not in outside,
                        "small": small})
    return {**case, "operation": "horizontal_flip_fallback" if fallback else operation,
            "route": detector.get("test_route"), "verdict": detector.get("status"),
            "parameters": {key: value for key, value in (mr.get("parameters") or {}).items()
                           if key in {"angle_degrees", "factor", "class_name"}},
            "pair": detector.get("detector_pair_sha256"), "objects": objects,
            "checkpoint": detector.get("checkpoint_sha256"),
            "thresholds": {key: value for key, value in (detector.get("detector_settings") or {}).items()
                           if key in {"image_size", "confidence", "nms_iou", "match_iou"}},
            "sourceReady": bool(case.get("original")) and yolo_labels(source) is not None,
            "followUpReady": bool(case.get("followUp") and detector.get("detector_pair_sha256")
                                  and conclusive and yolo_labels(follow_up) is not None)}


def findings_csv(cases, mode, class_name=None, small=None):
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["case", "class", "finding", "operation", "route", "pair_sha256", "instance",
                     "source_confidence", "follow_up_confidence", "checkpoint_sha256", "detector_thresholds"])
    for case in cases:
        for item in case["objects"]:
            failed = not item["matched"] if mode == "baseline" else item["lost"]
            if failed and (class_name is None or item["className"] == class_name) and (small is None or item["small"] == small):
                fields = [case["id"], item["className"], "baseline_miss" if mode == "baseline" else "lost_after_edit",
                          case["operation"], case["route"], case["pair"], item["id"],
                          item["sourceConfidence"], item["followUpConfidence"], case["checkpoint"],
                          json.dumps(case["thresholds"], sort_keys=True)]
                writer.writerow(["'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
                                 else value for value in fields])
    return output.getvalue().encode("utf-8")


def write_bundle(output, entries, *, mode, evidence, run_id):
    manifest = []
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("classes.txt", "\n".join(CLASS_NAMES) + "\n")
        for number, (case, images, labels) in enumerate(entries, start=1):
            stem = f"case-{number:04d}"
            source_digest = sha256()
            with images["source"].open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    source_digest.update(chunk)
            files = {}
            views = ("source", "followUp") if evidence else (("source",) if mode == "baseline" else ("followUp",))
            for view in views:
                path = images.get(view)
                if path is None:
                    continue
                name = f"{stem}-{view}"
                image_name = f"images/{name}{path.suffix.lower()}"
                archive.write(path, image_name, compress_type=ZIP_STORED)
                files[view] = {"image": image_name}
                if labels[view] is not None:
                    label_name = f"labels/{name}.txt"
                    archive.writestr(label_name, labels[view])
                    files[view]["labels"] = label_name
            if evidence and images.get("mask") is not None:
                mask = images["mask"]
                name = f"masks/{stem}{mask.suffix.lower()}"
                archive.write(mask, name, compress_type=ZIP_STORED)
                files["mask"] = name
            manifest.append({"case": case["id"], "source_group": source_digest.hexdigest(), "operation": case["operation"],
                             "route": case["route"], "verdict": case["verdict"], "pair_sha256": case["pair"],
                             "files": files, **({"object_evidence": case["objects"], "checkpoint_sha256": case["checkpoint"],
                                                 "detector_thresholds": case["thresholds"]} if evidence else {})})
        archive.writestr("manifest.json", json.dumps({"run": run_id, "view": mode, "cases": manifest}, indent=2))
        if not evidence:
            archive.writestr("README.txt", "Merge these images and labels into your training split using classes.txt.\n"
                             "Keep every image and its variants in one split. Use a separate test set for evaluation.\n")
    return len(manifest)
