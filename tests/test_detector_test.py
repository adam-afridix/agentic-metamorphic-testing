"""Exercise the validated pair gate and the annotation-based detector oracle."""

import hashlib
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml
from PIL import Image

import main
from amt.mr_generation.detector_test import compare_horizontal_flip, compare_pair
from amt.mr_generation.records import GenerationResult, SelectionDecision
from amt.mr_generation.visdrone_test_loader import TestImage


SETTINGS = {"match_iou": 0.5}
CAR = {"instance_ref": "frame:0", "class_name": "car", "box_xywh_norm": [0.2, 0.3, 0.2, 0.2]}
SOURCE_CAR = {"class_name": "car", "box_xyxy_norm": [0.1, 0.2, 0.3, 0.4], "confidence": 0.9}
FLIPPED_CAR = {**SOURCE_CAR, "box_xyxy_norm": [0.7, 0.2, 0.9, 0.4]}


class DetectorTests(TestCase):
    def test_flip_oracle_distinguishes_no_detection_from_no_supported_labels(self):
        person = {**CAR, "class_name": "pedestrian"}
        image = TestImage("frame", Path("frame.png"), 100, 100, [person])
        mr = {"type": "code_image", "parameters": {"operation": "horizontal_flip"}}
        edit = {"annotations": [{**person, "status": "kept", "box_xywh_norm": [0.8, 0.3, 0.2, 0.2]}]}
        config = {**SETTINGS, "class_aliases": {"pedestrian": "person", "people": "person"}}
        original = [{**SOURCE_CAR, "class_name": "person"}]
        edited = [{**FLIPPED_CAR, "class_name": "person"}]
        passed = compare_horizontal_flip(original, edited, {"person"}, image, mr, edit, config)
        self.assertEqual((passed["status"], passed["source_detection_count"], passed["follow_up_detection_count"]),
                         ("satisfied", 1, 1))
        missed = compare_horizontal_flip([], [], {"person"}, image, mr, edit, config)
        self.assertEqual((missed["status"], missed["failure_check"]),
                         ("potential_violation", "minimum_detection_coverage"))
        unsupported = compare_horizontal_flip([], [], {"truck"}, image, mr, edit, config)
        self.assertEqual(unsupported["status"], "inconclusive")

    def test_coverage_fallback_runs_even_without_a_selected_edit(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "frame.png"
            pixels = Image.new("RGB", (100, 100))
            pixels.putpixel((5, 15), (255, 0, 0))
            pixels.save(source)
            image = TestImage("frame", source, 100, 100, [{**CAR, "class_id": 3}])
            selection = root / "candidates.selection-I1.jsonl"
            selection.with_suffix(".validation-summary.jsonl").touch()
            checkpoint = root / "yolov8n.pt"
            checkpoint.write_bytes(b"test checkpoint")
            settings = {"code_image": {"seed": 0, "max_output_pixels": 10000},
                        "detector_test": {"checkpoint": str(checkpoint), "horizontal_flip_fallback": True, **SETTINGS}}
            with (patch.object(main, "iter_test_images", return_value=iter([image])),
                  patch("amt.mr_generation.detector_test.LocalDetector") as detector,
                  patch("builtins.print")):
                detector.return_value.predict.return_value = [SOURCE_CAR], [FLIPPED_CAR], {"car"}
                self.assertEqual(main.test_saved_pairs(root, selection, settings, iteration=1, limit=1), 0)
            actual_source, follow_up = detector.return_value.predict.call_args.args
            self.assertEqual(actual_source, source)
            with Image.open(follow_up) as flipped:
                self.assertEqual(flipped.getpixel((94, 15)), (255, 0, 0))
            record = json.loads(selection.with_suffix(".detector-tests.jsonl").read_text())
            self.assertEqual(record["status"], "satisfied")
            self.assertEqual(record["test_route"], "horizontal_flip_fallback")
            self.assertEqual(record["primary_test"]["status"], "skipped")

    def test_full_run_publishes_each_verdict_and_feeds_the_next_batch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images = []
            for number in range(1, 5):
                name = f"frame-{number}"
                source = root / f"{name}.png"
                pixels = Image.new("RGB", (100, 100))
                pixels.putpixel((5, 15), (255, 0, 0))
                pixels.save(source)
                images.append(TestImage(name, source, 100, 100,
                                        [{**CAR, "class_id": 3, "instance_ref": f"{name}:0"}]))
            settings = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text())
            checkpoint = root / "detector.pt"
            checkpoint.write_bytes(b"test checkpoint")
            settings["mr_generation"]["detector_test"]["checkpoint"] = str(checkpoint)
            settings["mr_generation"]["automatic_recovery"]["enabled"] = False
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(settings))
            report = root / "candidates.selection-I1.detector-tests.jsonl"
            predictions_seen = []
            generation_contexts = []
            selection_contexts = []

            def published_ids():
                return [json.loads(line)["image_id"] for line in report.read_text().splitlines()] if report.exists() else []

            def generate(image, *_args, history, coverage_summary, goal_offset, **_kwargs):
                generation_contexts.append((image.image_id, history, published_ids(), coverage_summary, goal_offset))
                return GenerationResult.model_validate({"image_id": image.image_id, "retrieved_mr_ids": [],
                    "candidates": [{"mr_id": "1", "type": "code_image",
                                    "gherkin": "Given a labeled image, flip it and retain detections.",
                                    "parameters": {"operation": "horizontal_flip"},
                                    "expected": {"class_change": "preserve", "annotation_rule": "Mirror boxes"}}]})

            def select(messages, _candidate_ids):
                candidates = json.loads(messages[-1]["content"])["candidates"]
                selection_contexts.append(candidates[0])
                return SelectionDecision(selected_candidate_id=None, reason="Exercise the fallback route")

            def predict(source, _follow_up):
                self.assertEqual(published_ids(), predictions_seen)
                predictions_seen.append(source.stem)
                return [SOURCE_CAR], ([FLIPPED_CAR] if source.stem != "frame-2" else []), {"car"}

            argv = ["main.py", "--select", "--execute-code", "--validate-all", "--test-detector", "--iteration", "1",
                    "--limit", "4", "--config", str(config), "--output", str(root / "candidates.jsonl")]
            with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images", side_effect=lambda _: iter(images)),
                  patch.object(main, "generate_pool", side_effect=generate), patch.object(main, "OllamaStages") as ollama,
                  patch("amt.mr_generation.detector_test.LocalDetector") as detector, patch("builtins.print")):
                ollama.return_value.model = "test-model"
                ollama.return_value.select_candidate.side_effect = select
                detector.return_value.predict.side_effect = predict
                self.assertEqual(main.main(), 0)

            self.assertEqual([entry[2] for entry in generation_contexts], [[], [], [], ["frame-1", "frame-2", "frame-3"]])
            self.assertEqual(published_ids(), [image.image_id for image in images])
            self.assertEqual([entry[4] for entry in generation_contexts], [0, 1, 2, 1])
            self.assertEqual(generation_contexts[3][3]["conclusive_flip_fallbacks"], 3)
            self.assertEqual(sum(generation_contexts[3][3]["conclusive_pairs_by_edit_type"].values()), 0)
            self.assertEqual(selection_contexts[3]["matched_test_counts"],
                             {"conclusive_pairs": 0, "violations": 0, "flip_fallbacks": 3, "flip_fallback_violations": 1})
            for context, expected_size in ((generation_contexts[3][1], 3), (selection_contexts[3]["matched_prior_attempts"], 2)):
                self.assertEqual(len(context), expected_size)
                self.assertTrue(all(entry["tested_route"] == "horizontal_flip_fallback" for entry in context))
                violation = next(entry for entry in context if entry["detector"] == "potential_violation")
                self.assertEqual(violation["lost_classes"], {"car": 1})

    def test_code_flip_uses_transformed_boxes_and_a_baseline_detection(self):
        image = TestImage("frame", Path("frame.png"), 100, 100, [CAR])
        mr = {"type": "code_image", "parameters": {"operation": "horizontal_flip"}}
        edit = {"annotations": [{**CAR, "status": "kept", "box_xywh_norm": [0.8, 0.3, 0.2, 0.2]}]}
        for original, edited, expected in (
            ([SOURCE_CAR], [FLIPPED_CAR], "satisfied"),
            ([SOURCE_CAR], [SOURCE_CAR], "potential_violation"),
            ([], [], "inconclusive"),
        ):
            with self.subTest(edited=edited, expected=expected):
                result = compare_pair(original, edited, {"car"}, image, mr, edit, None, SETTINGS)
                self.assertEqual(result["status"], expected)
        edit["annotations"][0]["status"] = "clipped"
        self.assertEqual(compare_pair([SOURCE_CAR], [], {"car"}, image, mr, edit, None, SETTINGS)["status"],
                         "inconclusive")

    def test_diffusion_requires_review_and_can_check_addition_and_removal(self):
        image = TestImage("frame", Path("frame.png"), 100, 100, [CAR])
        mr = {"type": "flux_masked_edit", "parameters": {"operation": "insert", "class_name": "car", "count": 1}}
        review = {"annotations": [CAR, {**CAR, "instance_ref": "new:1", "box_xywh_norm": [0.8, 0.3, 0.2, 0.2]}]}
        inputs = ([SOURCE_CAR], [SOURCE_CAR, FLIPPED_CAR], {"car"}, image, mr, {})
        self.assertEqual(compare_pair(*inputs, None, SETTINGS)["status"], "inconclusive")
        self.assertEqual(compare_pair(*inputs, review, SETTINGS)["status"], "satisfied")
        missing = compare_pair([SOURCE_CAR], [SOURCE_CAR], {"car"}, image, mr, {}, review, SETTINGS)
        self.assertEqual(missing["missed_added_instances"], ["new:1"])
        mr["parameters"] = {"operation": "remove", "target_ref": "frame:0"}
        review = {"annotations": [], "removed_source_refs": ["frame:0"]}
        self.assertEqual(compare_pair([SOURCE_CAR], [], {"car"}, image, mr, {}, review, SETTINGS)["status"],
                         "satisfied")
        residual = compare_pair([SOURCE_CAR], [SOURCE_CAR], {"car"}, image, mr, {}, review, SETTINGS)
        self.assertEqual(residual["residual_removed_predictions"], {"frame:0": [0]})
        self.assertEqual(compare_pair([], [], {"car"}, image, mr, {}, review, SETTINGS)["status"], "inconclusive")

    def test_cli_only_runs_pairs_with_a_current_pass(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "candidates.jsonl"
            selection = root / "candidates.selection-I1.jsonl"
            checkpoint = root / "yolov8n.pt"
            checkpoint.write_bytes(b"test checkpoint")
            config = {"checkpoint": str(checkpoint), **SETTINGS}
            settings = {"code_image": {"seed": 0}, "detector_test": config}
            selections, gates, edits, images = [], [], [], []
            for status in ("pass", "fail", "needs_review", "stale"):
                source, follow_up, labels = (root / f"{status}.{ext}" for ext in ("jpg", "png", "txt"))
                source.write_bytes(b"source")
                follow_up.write_bytes(b"follow-up")
                labels.write_text("", encoding="utf-8")
                image = TestImage(status, source, 100, 100, [CAR])
                mr = {"mr_id": f"MR-{status}-I1", "type": "code_image", "parameters": {"operation": "horizontal_flip"}}
                edit_digest = main.image_edit_input_digest(image, mr, settings["code_image"])
                edit = {"image_id": status, "mr_id": mr["mr_id"], "status": "executed", "input_sha256": edit_digest,
                        "image_path": str(follow_up), "label_path": str(labels), "review_status": "not_required",
                        "annotations": [{**CAR, "status": "kept", "box_xywh_norm": [0.8, 0.3, 0.2, 0.2]}]}
                signature = main.detector_pair_digest(image, edit, edit_digest, hashlib.sha256(b"follow-up").hexdigest())
                if status == "stale":
                    follow_up.write_bytes(b"modified after validation")
                gates.append({"image_id": status, "mr_id": mr["mr_id"], "iteration": 1,
                              "status": "pass" if status == "stale" else status, "detector_pair_sha256": signature})
                selections.append({"image_id": status, "status": "selected", "selected_mr": mr})
                edits.append(edit)
                images.append(image)
            for manifest, rows in ((selection, selections), (selection.with_suffix(".code.jsonl"), edits),
                                   (selection.with_suffix(".validation-summary.jsonl"), gates)):
                manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            argv = ["main.py", "--test-detector", "--iteration", "1", "--output", str(output)]
            config_data = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
            config_data["mr_generation"].update(settings)
            with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images", return_value=images),
                  patch("amt.mr_generation.detector_test.LocalDetector") as detector,
                  patch("yaml.safe_load", return_value=config_data),
                  patch("builtins.print")):
                detector.return_value.predict.return_value = [SOURCE_CAR], [FLIPPED_CAR], {"car"}
                self.assertEqual(main.main(), 0)
                detector.return_value.predict.assert_called_once_with(root / "pass.jpg", root / "pass.png")
            rows = selection.with_suffix(".detector-tests.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual({row["image_id"]: row["status"] for row in map(json.loads, rows)},
                             {"pass": "satisfied", "stale": "stale_validation"})
            with closing(sqlite3.connect(root / "mr_memory.sqlite3")) as database:
                saved = database.execute("""SELECT image_id, clip_validation, quality_status, detector_status
                                            FROM attempts""").fetchall()
            self.assertEqual(saved, [("pass", "not_applicable", "pass", "satisfied")])
