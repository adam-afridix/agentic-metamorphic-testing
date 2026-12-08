"""Local attempt history and bounded retrieval for MR prompts."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3


CHECKS = ("scenario_alignment", "clip_validation", "manipulation_verification", "logical_alignment")
DATABASE = "mr_memory.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL,
    image_id TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    mr_id TEXT NOT NULL,
    mr_digest TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    source_image_path TEXT,
    follow_up_image_path TEXT,
    mr_json TEXT NOT NULL,
    scene_json TEXT NOT NULL DEFAULT '{}',
    operation TEXT,
    target_class TEXT,
    size_band TEXT,
    edge_band TEXT,
    edit_status TEXT NOT NULL DEFAULT 'pending',
    edit_reason TEXT,
    edit_evidence_json TEXT NOT NULL DEFAULT '{}',
    pair_sha256 TEXT,
    annotation_review TEXT,
    scenario_alignment TEXT NOT NULL DEFAULT 'pending',
    clip_validation TEXT NOT NULL DEFAULT 'pending',
    manipulation_verification TEXT NOT NULL DEFAULT 'pending',
    logical_alignment TEXT NOT NULL DEFAULT 'pending',
    validation_evidence_json TEXT NOT NULL DEFAULT '{}',
    quality_status TEXT NOT NULL DEFAULT 'pending',
    detector_status TEXT NOT NULL DEFAULT 'not_run',
    detector_json TEXT,
    UNIQUE (scope, image_id, iteration, attempt_number)
);
CREATE INDEX IF NOT EXISTS attempts_mr ON attempts(scope, image_id, iteration, mr_digest, id);
CREATE INDEX IF NOT EXISTS attempts_operation ON attempts(scope, operation, target_class, id);
CREATE INDEX IF NOT EXISTS attempts_scene ON attempts(scope, size_band, edge_band, id);
"""


def serialized(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def reason(value) -> str:
    return " ".join(str(value or "").split())[:300]


def scene_features(image, mr: dict | None = None) -> dict:
    params = (mr or {}).get("parameters", {})
    target_ref, target_class = params.get("target_ref"), params.get("class_name")
    labels = image.instances
    targets = [item for item in labels if item["instance_ref"] == target_ref]
    if not targets and target_class:
        targets = [item for item in labels if item["class_name"] == target_class]
    boxes = [item["box_xywh_norm"] for item in (targets or labels)]
    short_sides = sorted(min(w * image.width, h * image.height) for _, _, w, h in boxes)
    near_edge = sum(min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) <= 0.05 for x, y, w, h in boxes)
    typical_size = short_sides[len(short_sides) // 2] if short_sides else None
    return {"class_counts": dict(Counter(item["class_name"] for item in labels)), "object_count": len(labels),
            "target_class": targets[0]["class_name"] if targets else target_class,
            "size_band": ("small" if typical_size < 16 else "larger") if typical_size is not None else None,
            "edge_band": ("near_edge" if near_edge else "interior") if boxes else None,
            "typical_short_side_px": round(typical_size, 1) if typical_size is not None else None,
            "near_edge_boxes": near_edge}


class AttemptMemory:
    def __init__(self, output_path: Path, history_limit: int):
        self.path = output_path.parent / DATABASE
        self.scope = output_path.name
        self.history_limit = history_limit
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self, *, write: bool = False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def key(self, image_id: str, iteration: int, mr: dict) -> tuple:
        return self.scope, image_id, iteration, hashlib.sha256(serialized(mr).encode()).hexdigest()

    def find(self, db, key, pair: str | None = None, hint: int | None = None):
        where = "scope = ? AND image_id = ? AND iteration = ? AND mr_digest = ?"
        if pair:
            return db.execute(f"""SELECT * FROM attempts WHERE {where} AND pair_sha256 = ?
                                  ORDER BY CASE WHEN id = ? THEN 0 ELSE 1 END, id DESC LIMIT 1""",
                              (*key, pair, hint)).fetchone()
        return db.execute(f"SELECT * FROM attempts WHERE {where} ORDER BY id DESC LIMIT 1", key).fetchone()

    def insert(self, db, key, mr, source_path, features, previous=None) -> int:
        number = db.execute("""SELECT COALESCE(MAX(attempt_number), 0) + 1 FROM attempts
                               WHERE scope = ? AND image_id = ? AND iteration = ?""", key[:3]).fetchone()[0]
        logical = previous["logical_alignment"] if previous else "pending"
        previous_evidence = json.loads(previous["validation_evidence_json"]) if previous else {}
        evidence = {"logical_alignment": previous_evidence["logical_alignment"]} if "logical_alignment" in previous_evidence else {}
        row = db.execute("""INSERT INTO attempts
            (scope, image_id, iteration, mr_digest, mr_id, attempt_number, source_image_path, mr_json,
             scene_json, operation, target_class, size_band, edge_band, clip_validation,
             manipulation_verification, logical_alignment, validation_evidence_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (*key, mr["mr_id"], number, source_path, serialized(mr), serialized(features),
             mr.get("parameters", {}).get("operation"), features.get("target_class"), features.get("size_band"),
             features.get("edge_band"), "not_applicable" if mr["type"] == "code_image" else "pending",
             "not_applicable" if mr["type"] == "code_image" else "pending", logical, serialized(evidence)))
        self.refresh_quality(db, row.lastrowid)
        return row.lastrowid

    def selection(self, image_id, iteration, mr, source_path=None, features=None) -> None:
        key = self.key(image_id, iteration, mr)
        with self.connection(write=True) as db:
            if self.find(db, key) is None:
                self.insert(db, key, mr, source_path, features or {})

    def start_edit(self, image_id, iteration, mr, source_path, features) -> int:
        key = self.key(image_id, iteration, mr)
        with self.connection(write=True) as db:
            previous = self.find(db, key)
            if previous is not None and previous["edit_status"] == "pending":
                attempt_id = previous["id"]
            else:
                attempt_id = self.insert(db, key, mr, source_path, features, previous)
            db.execute("""UPDATE attempts SET edit_status = 'running', source_image_path = ?, scene_json = ?,
                          target_class = ?, size_band = ?, edge_band = ? WHERE id = ?""",
                       (source_path, serialized(features), features.get("target_class"), features.get("size_band"),
                        features.get("edge_band"), attempt_id))
            return attempt_id

    def update_edit(self, db, attempt_id, edit, follow_up_path, pair) -> None:
        review = edit.get("review_status") if edit["status"] == "executed" else None
        edit_reason = edit.get("reason") or edit.get("error") or "; ".join(edit.get("review_reasons", []))
        evidence = {key: edit[key] for key in ("input_sha256", "settings", "seed", "prompt", "instruction", "feedback")
                    if key in edit}
        db.execute("""UPDATE attempts SET edit_status = ?, edit_reason = ?, follow_up_image_path = ?, pair_sha256 = ?,
                      annotation_review = ?, edit_evidence_json = ? WHERE id = ?""",
                   (edit["status"], reason(edit_reason), follow_up_path, pair, review, serialized(evidence), attempt_id))
        self.refresh_quality(db, attempt_id)

    def finish_edit(self, attempt_id, edit, follow_up_path, pair) -> None:
        with self.connection(write=True) as db:
            self.update_edit(db, attempt_id, edit, follow_up_path, pair)

    def observe_edit(self, image, iteration, mr, edit, source_path, follow_up_path, pair) -> int:
        """Link old manifests the first time their exact saved pair is validated."""
        key = self.key(image.image_id, iteration, mr)
        with self.connection(write=True) as db:
            existing = self.find(db, key, pair, edit.get("memory_attempt_id"))
            if existing is not None:
                return existing["id"]
            features = scene_features(image, mr)
            previous = self.find(db, key)
            interrupted = db.execute("""SELECT id FROM attempts WHERE scope = ? AND image_id = ? AND iteration = ?
                                        AND mr_digest = ? AND id = ? AND edit_status = 'running' AND pair_sha256 IS NULL""",
                                     (*key, edit.get("memory_attempt_id"))).fetchone()
            reusable = interrupted or (previous if previous is not None and previous["edit_status"] == "pending" else None)
            if reusable is not None:
                attempt_id = reusable["id"]
                db.execute("""UPDATE attempts SET source_image_path = ?, scene_json = ?, target_class = ?,
                              size_band = ?, edge_band = ? WHERE id = ?""",
                           (source_path, serialized(features), features["target_class"], features["size_band"],
                            features["edge_band"], attempt_id))
            else:
                attempt_id = self.insert(db, key, mr, source_path, features, previous)
            self.update_edit(db, attempt_id, edit, follow_up_path, pair)
            return attempt_id

    def update_check(self, db, attempt_id, check, record) -> None:
        if check not in CHECKS:
            raise ValueError(f"Unknown validation check: {check}")
        previous = db.execute("SELECT validation_evidence_json FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        evidence = json.loads(previous[0])
        evidence[check] = {key: record[key] for key in
                           ("model", "cosine_similarity", "after_similarity_gain", "after_vs_before_margin_gain",
                            "support_counts") if key in record}
        evidence[check]["reason"] = reason(record.get("reason"))
        status = "needs_review" if record["status"] in {"error", "unverified"} else record["status"]
        db.execute(f"UPDATE attempts SET {check} = ?, validation_evidence_json = ? WHERE id = ?",
                   (status, serialized(evidence), attempt_id))
        self.refresh_quality(db, attempt_id)

    def validation(self, attempt_id, check, record) -> None:
        with self.connection(write=True) as db:
            self.update_check(db, attempt_id, check, record)

    def logical(self, image_id, iteration, mr, source_path, record) -> None:
        key = self.key(image_id, iteration, mr)
        with self.connection(write=True) as db:
            rows = db.execute("SELECT id FROM attempts WHERE scope = ? AND image_id = ? AND iteration = ? AND mr_digest = ?",
                              key).fetchall()
            attempt_ids = [row["id"] for row in rows] or [self.insert(db, key, mr, source_path, {})]
            for attempt_id in attempt_ids:
                self.update_check(db, attempt_id, "logical_alignment", record)

    def refresh_quality(self, db, attempt_id) -> None:
        row = db.execute("""SELECT scenario_alignment, manipulation_verification, logical_alignment, annotation_review,
                                   edit_status FROM attempts WHERE id = ?""", (attempt_id,)).fetchone()
        required = {row[key] for key in ("scenario_alignment", "manipulation_verification", "logical_alignment")}
        required.discard("not_applicable")
        if "fail" in required:
            quality = "fail"
        elif required == {"pass"} and (row["edit_status"] != "executed" or row["annotation_review"] == "not_required"):
            quality = "pass"
        elif required == {"pending"} and row["edit_status"] in {"pending", "running", "edited", "executed"}:
            quality = "pending"
        else:
            quality = "needs_review"
        db.execute("UPDATE attempts SET quality_status = ? WHERE id = ?", (quality, attempt_id))

    def detector(self, attempt_id, record, gate) -> None:
        tested = {key: record[key] for key in ("checkpoint_sha256", "detector_settings", "source_predictions",
                  "follow_up_predictions", "source_matches", "follow_up_matches", "lost_instances",
                  "missed_added_instances", "residual_removed_predictions", "untested_targets", "test_route",
                  "lost_classes") if key in record}
        tested["reason"] = reason(record.get("reason"))
        with self.connection(write=True) as db:
            # The published gate binds the required statuses to the same image pair.
            for check, status in gate.get("required_checks", {}).items():
                if check in CHECKS and status in {"pass", "fail", "needs_review"}:
                    db.execute(f"UPDATE attempts SET {check} = ? WHERE id = ? AND {check} = 'pending'",
                               (status, attempt_id))
            db.execute("""UPDATE attempts SET quality_status = CASE
                          WHEN scenario_alignment IN ('fail', 'needs_review')
                            OR logical_alignment IN ('fail', 'needs_review')
                            OR manipulation_verification IN ('fail', 'needs_review') THEN quality_status
                          ELSE 'pass' END, detector_status = ?, detector_json = ? WHERE id = ?""",
                       (record["status"], serialized(tested), attempt_id))

    def history(self, image, candidates=(), *, prior_images=None) -> list[dict]:
        features = scene_features(image)
        operations = sorted({item.parameters["operation"] for item in candidates if item.parameters.get("operation")})
        classes = sorted({*features["class_counts"], *(item.parameters["class_name"] for item in candidates
                                                       if item.parameters.get("class_name"))})
        prior_scope = "" if prior_images is None else "AND image_id IN (SELECT value FROM json_each(?))"
        prior_args = () if prior_images is None else (serialized(sorted(prior_images)),)
        with self.connection() as db:
            previous = db.execute("""SELECT * FROM attempts WHERE scope = ? AND image_id = ?
                                     ORDER BY iteration DESC, id DESC LIMIT ?""",
                                  (self.scope, image.image_id, self.history_limit)).fetchall()
            if len(previous) < self.history_limit:
                operation_slots = ",".join("?" for _ in operations) or "NULL"
                class_slots = ",".join("?" for _ in classes) or "NULL"
                similar = db.execute(f"""SELECT * FROM attempts WHERE scope = ? AND image_id != ?
                    AND quality_status != 'pending' {prior_scope}
                    AND (operation IN ({operation_slots}) OR target_class IN ({class_slots})
                         OR (size_band = ? AND edge_band = ?))
                    ORDER BY detector_status IN ('satisfied', 'potential_violation') DESC,
                             CASE WHEN size_band = ? AND edge_band = ? THEN 0 ELSE 1 END, id DESC LIMIT ?""",
                    (self.scope, image.image_id, *prior_args, *operations, *classes, features["size_band"], features["edge_band"],
                     features["size_band"], features["edge_band"], self.history_limit - len(previous))).fetchall()
                previous.extend(similar)
            if len(previous) < self.history_limit:
                included = {row["id"] for row in previous}
                recent = db.execute(f"""SELECT * FROM attempts WHERE scope = ? AND image_id != ? {prior_scope}
                    AND quality_status = 'pass' AND detector_status IN ('satisfied', 'potential_violation')
                    ORDER BY id DESC LIMIT ?""", (self.scope, image.image_id, *prior_args, self.history_limit)).fetchall()
                previous.extend(row for row in recent if row["id"] not in included)
        return [self.prompt_record(row, same_image=row["image_id"] == image.image_id)
                for row in previous[:self.history_limit]]

    def coverage_summary(self, image, *, prior_images=None) -> dict:
        """Summarize unique conclusive pairs and keep flip fallbacks separate."""
        prior_scope = "" if prior_images is None else "AND image_id IN (SELECT value FROM json_each(?))"
        prior_args = () if prior_images is None else (serialized(sorted(prior_images)),)
        with self.connection() as db:
            rows = db.execute(f"""SELECT pair_sha256, operation, size_band, edge_band, detector_status,
                       json_extract(mr_json, '$.type') AS mr_type,
                       json_extract(detector_json, '$.test_route') AS route
                FROM attempts WHERE scope = ? AND image_id != ? {prior_scope} AND pair_sha256 IS NOT NULL
                    AND quality_status = 'pass' AND detector_status IN ('satisfied', 'potential_violation')
                ORDER BY id""", (self.scope, image.image_id, *prior_args)).fetchall()
        unique = {row["pair_sha256"]: row for row in rows}
        by_type = dict.fromkeys(("code_image", "flux_masked_edit", "instruct_edit"), 0)
        by_operation = Counter()
        slice_tests = Counter()
        slice_failures = Counter()
        fallbacks = 0
        for row in unique.values():
            if row["route"] == "horizontal_flip_fallback":
                fallbacks += 1
                continue
            if row["mr_type"] not in by_type or not row["operation"]:
                continue
            by_type[row["mr_type"]] += 1
            by_operation[row["operation"]] += 1
            scene_slice = (row["operation"], row["size_band"], row["edge_band"])
            slice_tests[scene_slice] += 1
            if row["detector_status"] == "potential_violation":
                slice_failures[scene_slice] += 1
        return {"conclusive_pairs_by_edit_type": by_type,
                "most_tested_operations": dict(by_operation.most_common(5)),
                "failure_slices": [{"operation": key[0], "scene_box_size": key[1], "scene_edge_band": key[2],
                                    "violations": count, "conclusive_pairs": slice_tests[key]}
                                   for key, count in slice_failures.most_common(3)],
                "conclusive_flip_fallbacks": fallbacks}

    def candidate_evidence(self, image, candidates, *, prior_images=None) -> dict[str, dict]:
        """Match attempts to each blind candidate's edit type, operation and target class."""
        prior_scope = "" if prior_images is None else "AND image_id IN (SELECT value FROM json_each(?))"
        prior_args = () if prior_images is None else (serialized(sorted(prior_images)),)
        evidence = {}
        with self.connection() as db:
            for candidate_id, candidate in candidates.items():
                operation = candidate.parameters.get("operation")
                features = scene_features(image, candidate.model_dump())
                targeted = candidate.parameters.get("class_name") or candidate.parameters.get("target_ref")
                target_class = features["target_class"] if targeted else None
                matches = f"""FROM attempts WHERE scope = ? AND operation = ?
                    AND json_extract(mr_json, '$.type') = ? AND quality_status != 'pending'
                    AND (? IS NULL OR target_class = ?)
                    AND (image_id = ? OR (image_id != ? {prior_scope}))"""
                match_args = (self.scope, operation, candidate.type, target_class, target_class,
                              image.image_id, image.image_id, *prior_args)
                rows = db.execute(f"""SELECT * {matches}
                    ORDER BY (image_id = ?) DESC,
                             detector_status IN ('satisfied', 'potential_violation') DESC,
                             (size_band IS ? AND edge_band IS ?) DESC, id DESC LIMIT ?""",
                    (*match_args, image.image_id,
                     features["size_band"], features["edge_band"], min(2, self.history_limit))).fetchall()
                tested = db.execute(f"""SELECT
                        coalesce(json_extract(detector_json, '$.test_route'), '') = 'horizontal_flip_fallback' AS fallback,
                        count(DISTINCT pair_sha256) AS conclusive_pairs,
                        count(DISTINCT CASE WHEN detector_status = 'potential_violation' THEN pair_sha256 END) AS violations
                    {matches} AND quality_status = 'pass' AND detector_status IN ('satisfied', 'potential_violation')
                    GROUP BY fallback""", match_args).fetchall()
                counts = {row["fallback"]: (row["conclusive_pairs"], row["violations"]) for row in tested}
                pairs, violations = counts.get(0, (0, 0))
                flips, flip_violations = counts.get(1, (0, 0))
                evidence[candidate_id] = {
                    "matched_prior_attempts": [self.prompt_record(row, same_image=row["image_id"] == image.image_id)
                                               for row in rows],
                    "matched_test_counts": {"conclusive_pairs": pairs, "violations": violations,
                                           "flip_fallbacks": flips, "flip_fallback_violations": flip_violations},
                }
        return evidence

    @staticmethod
    def prompt_record(row, *, same_image: bool) -> dict:
        evidence = json.loads(row["validation_evidence_json"])
        checks = {key: {"status": row[key], "reason": reason(evidence.get(key, {}).get("reason"))[:160]}
                  for key in CHECKS if row[key] not in {"pending", "not_applicable"}}
        detector = json.loads(row["detector_json"] or "{}")
        detector_result = row["detector_status"] if row["quality_status"] == "pass" else "not_run"
        mr = json.loads(row["mr_json"])
        params = mr.get("parameters", {})
        scene = json.loads(row["scene_json"])
        return {"same_image": same_image, "iteration": row["iteration"], "attempt": row["attempt_number"],
                "edit_type": mr.get("type"), "operation": row["operation"], "target_class": row["target_class"],
                "target_ref": params.get("target_ref") if same_image else None,
                "parameters": {key: value for key, value in params.items() if type(value) in {int, float, bool}},
                "scene": {"size": row["size_band"], "edge": row["edge_band"], "objects": scene.get("object_count")},
                "edit": row["edit_status"], "edit_reason": row["edit_reason"], "checks": checks,
                "quality": row["quality_status"], "detector": detector_result,
                "tested_route": detector.get("test_route") if detector_result != "not_run" else None,
                "detector_reason": reason(detector.get("reason"))[:160] if detector_result != "not_run" else "",
                "lost_classes": detector.get("lost_classes", {}) if detector_result != "not_run" else {},
                "lost_detections": len(detector.get("lost_instances", [])) if detector_result != "not_run" else 0,
                "missed_additions": len(detector.get("missed_added_instances", [])) if detector_result != "not_run" else 0}
