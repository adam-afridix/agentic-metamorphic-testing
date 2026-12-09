"""Exercise the two visual passes without a live Ollama server."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml
from PIL import Image

import main
from amt.mr_generation.manipulation_verification import (
    CoherenceReport, DifferenceReport, verify_manipulation,
)
from amt.mr_generation.ollama_generation import OllamaStages
from amt.mr_generation.visdrone_test_loader import TestImage


OBSERVED = {"kind": "removal", "description": "The white car disappeared.", "location": "lower-left lane"}
JUDGMENT = {"requested_effect": "present", "changes": [{"id": 1, "alignment": "intended"}],
            "additional_unintended_change": None, "reason": "The white car is gone from the lane."}


class ManipulationVerificationTests(TestCase):
    def test_ollama_requests_identify_changes_before_exposing_instruction(self):
        validator = OllamaStages(host="http://localhost:11434", model="qwen3-vl:8b-instruct",
                                 timeout_s=10, num_ctx=8192)
        context = {"operation": "remove", "instruction": "Remove only the white car.",
                   "edit_region_xyxy_normalized": [0.1, 0.2, 0.3, 0.4]}
        replies = [{"changes": [{**OBSERVED, "box_xyxy_1000": [100, 200, 300, 400]}],
                    "comparison_complete": True}, JUDGMENT]
        observed_with_box = {"id": 1, **OBSERVED, "box_xyxy_normalized": [0.1, 0.2, 0.3, 0.4]}
        with patch("urllib.request.urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.read.side_effect = [json.dumps({"message": {"content": json.dumps(reply)}}).encode()
                                         for reply in replies]
            result = verify_manipulation(validator, "source-data", "follow-up-data", context)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["changes"], [{**observed_with_box, "alignment": "intended"}])
        first, second = [json.loads(call.args[0].data) for call in request.call_args_list]
        self.assertNotIn(context["instruction"], json.dumps(first))
        self.assertNotIn("edit_region_xyxy_normalized", json.dumps(first))
        self.assertEqual(first["messages"][-1]["images"], ["source-data", "follow-up-data"])
        self.assertEqual(second["messages"][-1]["images"], ["source-data", "follow-up-data"])
        evidence = json.loads(second["messages"][-1]["content"])
        self.assertEqual(evidence["requested_edit"], context)
        self.assertEqual(evidence["detected_changes"], [observed_with_box])
        self.assertEqual(second["keep_alive"], 0)

    def test_missing_effect_unintended_changes_and_uncertainty(self):
        variants = [
            ({"requested_effect": "missing"}, True, "fail"),
            ({"changes": [{"id": 1, "alignment": "unintended"}]}, True, "fail"),
            ({"additional_unintended_change": "A lane marking also disappeared."}, True, "fail"),
            ({"changes": [{"id": 1, "alignment": "unclear"}]}, True, "needs_review"),
            ({}, False, "needs_review"),
        ]
        validator = OllamaStages(host="http://localhost:11434", model="qwen3-vl:8b-instruct",
                                 timeout_s=10, num_ctx=8192)
        for changes, complete, expected in variants:
            with self.subTest(changes=changes, complete=complete):
                difference = DifferenceReport(changes=[OBSERVED], comparison_complete=complete)
                report = CoherenceReport.model_validate({**JUDGMENT, **changes})
                with patch.object(validator, "compare_images", side_effect=[difference, report]):
                    result = verify_manipulation(validator, "a", "b", {"instruction": "Remove the car."})
                self.assertEqual(result["status"], expected)
        wrong_id = CoherenceReport.model_validate({**JUDGMENT, "changes": [{"id": 2, "alignment": "intended"}]})
        with patch.object(validator, "compare_images", side_effect=[difference, wrong_id, wrong_id]):
            with self.assertRaisesRegex(ValueError, "exactly once"):
                verify_manipulation(validator, "a", "b", {"instruction": "Remove the car."})

        with patch.object(validator, "compare_images",
                          side_effect=[difference, wrong_id, CoherenceReport.model_validate(JUDGMENT)]) as compare:
            result = verify_manipulation(validator, "a", "b", {"instruction": "Remove the car."})
        self.assertEqual(result["changes"][0]["alignment"], "intended")
        self.assertIn("these IDs exactly once: [1]", compare.call_args.args[0][-1]["content"])

    def test_saved_flux_pair_uses_mask_and_target_and_reuses_result(self):
        settings = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))["mr_generation"]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, follow_up, mask = (root / f"{name}.png" for name in ("source", "edit", "mask"))
            Image.new("RGB", (20, 10)).save(source)
            Image.new("RGB", (20, 10), "white").save(follow_up)
            pixels = Image.new("L", (20, 10))
            pixels.paste(255, (2, 2, 8, 6))
            pixels.save(mask)
            annotation = {"instance_ref": "source:0", "class_id": 3, "class_name": "car",
                          "box_xywh_norm": [0.25, 0.4, 0.3, 0.4]}
            image = TestImage("source", source, 20, 10, [annotation])
            mr = {"mr_id": "MR-source-I1", "type": "flux_masked_edit", "parameters": {
                "operation": "remove", "prompt": "Remove the white car.", "target_ref": "source:0",
            }}
            output = root / "candidates.jsonl"
            selection = output.with_suffix(".selection-I1.jsonl")
            selection.write_text(json.dumps({"status": "selected", "image_id": "source", "selected_mr": mr}) + "\n")
            edit = {"status": "edited", "image_id": "source", "mr_id": mr["mr_id"],
                    "image_path": str(follow_up), "mask_path": str(mask),
                    "input_sha256": main.flux_input_digest(image, mr, mask, settings["flux"])}
            selection.with_suffix(".flux.jsonl").write_text(json.dumps(edit) + "\n")
            args = ["main.py", "--verify-manipulation", "--iteration", "1", "--output", str(output)]
            replies = [DifferenceReport(changes=[OBSERVED], comparison_complete=True),
                       CoherenceReport.model_validate(JUDGMENT)]
            with (patch.object(sys, "argv", args), patch.object(main, "iter_test_images", return_value=[image]),
                  patch.object(OllamaStages, "compare_images", side_effect=replies) as compare,
                  patch("builtins.print")):
                self.assertEqual(main.main(), 0)
                self.assertEqual(main.main(), 0)
                self.assertEqual(compare.call_count, 2)
            log = selection.with_suffix(".manipulation-verification.jsonl").read_text().splitlines()
            self.assertEqual(len(log), 1)
            result = json.loads(log[0])
            self.assertEqual(result["status"], "pass")
            self.assertEqual(result["requested_edit"]["target_annotation"], annotation)
            self.assertEqual(result["requested_edit"]["edit_region_xyxy_normalized"], [0.1, 0.2, 0.4, 0.6])
