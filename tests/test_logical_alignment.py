"""Verify sampling independence, agreement handling, and the saved-case verdict."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import main
from amt.mr_generation.logical_alignment import Consequence, SupportReport, assess_logical_alignment
from amt.mr_generation.ollama_generation import OllamaStages


MR = {
    "mr_id": "MR-frame-I1", "type": "flux_masked_edit",
    "gherkin": "Given one annotated white car\nWhen that car is removed\nThen its annotation is removed",
    "parameters": {"operation": "remove"},
    "expected": {"class_change": "remove", "annotation_rule": "drop the target annotation"},
}
SETTINGS = {"samples": 3, "temperature": 0.7, "seed": 0}


def report(verdicts):
    return {"samples": [{"id": index, "verdict": verdict, "reason": "Test comparison."}
                        for index, verdict in enumerate(verdicts, 1)]}


class LogicalAlignmentTests(TestCase):
    def validator(self):
        return OllamaStages(host="http://localhost:11434", model="qwen3:14b-q8_0", timeout_s=10, num_ctx=8192)

    def test_sample_requests_hide_then_and_use_distinct_seeds(self):
        samples = [{"consequence": f"Remove the object's annotation ({index})."} for index in range(3)]
        replies = [*samples, report(["supportive"] * 3)]
        with patch("urllib.request.urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.read.side_effect = [json.dumps({"message": {"content": json.dumps(reply)}}).encode()
                                         for reply in replies]
            result = assess_logical_alignment(self.validator(), MR, SETTINGS)
        bodies = [json.loads(call.args[0].data) for call in request.call_args_list]
        for index, body in enumerate(bodies[:3]):
            content = json.loads(body["messages"][-1]["content"])
            self.assertNotIn("then", content)
            self.assertNotIn("expected", content)
            self.assertEqual(body["options"]["seed"], index)
            self.assertEqual(body["options"]["temperature"], 0.7)
        comparison = json.loads(bodies[3]["messages"][-1]["content"])
        self.assertEqual(comparison["then"], "its annotation is removed")
        self.assertEqual(comparison["expected"], MR["expected"])
        self.assertEqual(len(comparison["samples"]), 3)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(len(result["samples"]), 3)

    def test_unanimous_contradiction_and_mixed_evidence(self):
        validator = self.validator()
        sample = Consequence(consequence="The removed object should lose its label.")
        for verdicts, outcome in ((["contradictory"] * 3, "fail"),
                                  (["supportive", "contradictory", "unclear"], "needs_review")):
            with self.subTest(outcome=outcome):
                replies = [sample] * 3 + [SupportReport.model_validate(report(verdicts))]
                with patch.object(validator, "assess_text", side_effect=replies):
                    self.assertEqual(assess_logical_alignment(validator, MR, SETTINGS)["status"], outcome)
        with patch.object(validator, "assess_text") as request:
            broken = {**MR, "gherkin": "When a car disappears"}
            self.assertEqual(assess_logical_alignment(validator, broken, SETTINGS)["status"], "fail")
            request.assert_not_called()

    def test_logical_cli_reuses_saved_verdict_without_loading_dataset(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "candidate.jsonl"
            selection = output.with_suffix(".selection-I1.jsonl")
            selection.write_text(json.dumps({"status": "selected", "image_id": "frame", "selected_mr": MR}) + "\n")
            argv = ["main.py", "--validate-logical", "--iteration", "1", "--output", str(output)]
            sample = Consequence(consequence="The removed object should lose its label.")
            replies = [sample] * 3 + [SupportReport.model_validate(report(["supportive"] * 3))]
            with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images") as frames,
                  patch.object(OllamaStages, "assess_text", side_effect=replies) as model, patch("builtins.print")):
                self.assertEqual(main.main(), 0)
                self.assertEqual(main.main(), 0)
                self.assertEqual(model.call_count, 4)
                frames.assert_not_called()
            record = json.loads(selection.with_suffix(".logical-alignment.jsonl").read_text())
            self.assertEqual(record["status"], "pass")

    def test_combined_summary_keeps_clip_separate_and_requires_paper_checks(self):
        with TemporaryDirectory() as temporary:
            selection = Path(temporary) / "candidate.selection-I1.jsonl"
            rows = [{"status": "selected", "image_id": key, "selected_mr": MR}
                    for key in ("good", "failed", "pending")]
            selection.write_text("".join(json.dumps(row) + "\n" for row in rows))
            results = {
                "logical_alignment": {"good": "pass", "failed": "fail", "pending": "pass"},
                "scenario_alignment": {"good": "pass"},
                "manipulation_verification": {"good": "pass"},
                "clip_validation": {"good": "needs_review"},
            }
            with patch("builtins.print"):
                main.write_validation_summary(selection, 1, results)
            rows = [json.loads(line) for line in selection.with_suffix(".validation-summary.jsonl").read_text().splitlines()]
            records = {row["image_id"]: row for row in rows}
            self.assertEqual(records["good"]["status"], "pass")
            self.assertEqual(records["good"]["clip_validation"], "needs_review")
            self.assertEqual(records["failed"]["status"], "fail")
            self.assertEqual(records["pending"]["status"], "needs_review")

    def test_code_annotation_flags_block_pass_and_keep_reasons(self):
        with TemporaryDirectory() as temporary:
            selection = Path(temporary) / "candidate.selection-I1.jsonl"
            image_ids = ("clean", "flagged", "missing", "other_mr", "failed")
            selection.write_text("".join(json.dumps({
                "status": "selected", "image_id": image_id,
                "selected_mr": {**MR, "mr_id": f"MR-{image_id}-I1", "type": "code_image"},
            }) + "\n" for image_id in image_ids), encoding="utf-8")
            reason = "The crop excludes labels for partially visible objects"
            cases = [
                ("clean", "MR-clean-I1", "not_required", []),
                ("flagged", "MR-flagged-I1", "pending", [reason]),
                ("other_mr", "MR-different-I1", "not_required", []),
                ("failed", "MR-failed-I1", "pending", [reason]),
            ]
            selection.with_suffix(".code.jsonl").write_text("".join(json.dumps({
                "status": "executed", "image_id": image_id, "mr_id": mr_id,
                "review_status": status, "review_reasons": reasons,
            }) + "\n" for image_id, mr_id, status, reasons in cases), encoding="utf-8")
            results = {
                "logical_alignment": dict.fromkeys(image_ids, "pass") | {"failed": "fail"},
                "scenario_alignment": dict.fromkeys(image_ids, "pass"),
                "manipulation_verification": {},
                "clip_validation": {},
            }
            with patch("builtins.print"):
                main.write_validation_summary(selection, 1, results)
            lines = selection.with_suffix(".validation-summary.jsonl").read_text(encoding="utf-8").splitlines()
            records = {row["image_id"]: row for row in map(json.loads, lines)}
            self.assertEqual({key: row["status"] for key, row in records.items()}, {
                "clean": "pass", "flagged": "needs_review", "missing": "needs_review",
                "other_mr": "needs_review", "failed": "fail",
            })
            self.assertEqual(records["flagged"]["code_annotation_review"], {
                "status": "pending", "reasons": [reason],
            })
