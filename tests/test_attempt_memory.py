"""Regression coverage for attempt identity and vectorless prompt context."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from main import AttemptMemory, scene_features
from amt.mr_generation.prompt_builder import build_messages
from amt.mr_generation.records import CandidateMR
from amt.mr_generation.selection import build_selection_messages
from amt.mr_generation.visdrone_test_loader import TestImage


MR = {"mr_id": "MR-frame-I1", "type": "flux_masked_edit",
      "parameters": {"operation": "insert", "class_name": "car", "count": 1},
      "gherkin": "Given a road\nWhen adding one car\nThen detect the added car",
      "expected": {"class_change": "add", "annotation_rule": "add a box after review"}}


class AttemptMemoryTests(TestCase):
    def test_retry_keeps_failed_attempt_and_links_detector_to_exact_passed_pair(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "candidates.jsonl"
            image = TestImage("frame", Path("images/frame.png"), 100, 100, [])
            memory = AttemptMemory(output, 4)
            key = (image.image_id, 1, MR)
            features = scene_features(image, MR)
            memory.selection(*key, str(image.image_path), features)
            first = memory.start_edit(*key, str(image.image_path), features)
            memory.finish_edit(first, {"status": "edited"}, "edits/first.png", "pair-one")
            memory.logical(*key, str(image.image_path), {"status": "pass", "reason": "Expected result follows"})
            memory.validation(first, "scenario_alignment", {"status": "pass"})
            memory.validation(first, "manipulation_verification", {"status": "fail", "reason": "Wrong lane was edited"})
            second = memory.start_edit(*key, str(image.image_path), features)
            memory.finish_edit(second, {"status": "edited", "feedback": "Use the right lane"}, "edits/second.png", "pair-two")
            self.assertNotEqual(first, second)

            reopened = AttemptMemory(output, 4)
            edit = {"status": "edited", "memory_attempt_id": second}
            self.assertEqual(reopened.observe_edit(image, 1, MR, edit, str(image.image_path), "edits/first.png",
                                                   "pair-one"), first)
            reopened.validation(second, "scenario_alignment", {"status": "pass"})
            reopened.validation(second, "manipulation_verification", {"status": "pass"})
            reopened.validation(second, "clip_validation", {"status": "needs_review", "cosine_similarity": [[1, 0], [0, 1]]})
            gate = {"required_checks": {"scenario_alignment": "pass", "logical_alignment": "pass",
                                        "manipulation_verification": "pass"}}
            reopened.detector(second, {"status": "potential_violation", "reason": "Missed the reviewed car",
                                      "missed_added_instances": ["new:1"], "source_predictions": [],
                                      "follow_up_predictions": []}, gate)
            with reopened.connection() as db:
                rows = db.execute("SELECT * FROM attempts ORDER BY attempt_number").fetchall()
            self.assertEqual([(row["attempt_number"], row["follow_up_image_path"], row["quality_status"],
                               row["detector_status"]) for row in rows],
                             [(1, "edits/first.png", "fail", "not_run"),
                              (2, "edits/second.png", "pass", "potential_violation")])
            self.assertEqual(json.loads(rows[1]["edit_evidence_json"])["feedback"], "Use the right lane")
            self.assertEqual(json.loads(rows[1]["validation_evidence_json"])["clip_validation"]["cosine_similarity"],
                             [[1, 0], [0, 1]])
            self.assertEqual(reopened.history(image)[0]["missed_additions"], 1)

    def test_history_prioritizes_same_image_and_omits_generator_identity_from_prompts(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "candidates.jsonl"
            memory = AttemptMemory(output, 2)
            current = TestImage("frame", Path("frame.png"), 100, 100, [])
            memory.selection(current.image_id, 1, MR, "frame.png", scene_features(current, MR))
            for image_id in ("unrelated", "similar"):
                label = "bus" if image_id == "unrelated" else "car"
                mr = {**MR, "parameters": {"operation": "remove" if label == "bus" else "insert", "class_name": label}}
                image = TestImage(image_id, Path(f"{image_id}.png"), 100, 100, [])
                attempt = memory.start_edit(image.image_id, 1, mr, str(image.image_path), scene_features(image, mr))
                memory.finish_edit(attempt, {"status": "needs_review", "reason": "Edit could not be verified"}, None, None)
            pool = {"A": CandidateMR.model_validate(MR)}
            history = memory.history(current, pool.values())
            self.assertEqual([entry["same_image"] for entry in history], [True, False])
            self.assertTrue(all(entry["target_class"] == "car" for entry in history))
            refs = SimpleNamespace(structure="", predefined=SimpleNamespace(rules=""), domain_knowledge="")
            generator = build_messages(current, "road", refs, "", history=history)
            self.assertIn("Prior attempt evidence", generator[-1]["content"])
            selector = json.loads(build_selection_messages(current, None, pool, history=history)[-1]["content"])
            self.assertEqual(selector["prior_attempt_evidence"], history)
            self.assertNotIn("generator_model", generator[-1]["content"])
            self.assertNotIn("generator_model", selector["prior_attempt_evidence"][0])
