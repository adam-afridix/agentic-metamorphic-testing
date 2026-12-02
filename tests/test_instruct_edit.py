"""Exercise the InstructPix2Pix stage without model weights or CUDA."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml
from PIL import Image

import main
from amt.mr_generation.instruct_edit import InstructEditor, InstructNeedsReview
from amt.mr_generation.visdrone_test_loader import TestImage


class InstructEditTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        settings = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        self.settings = {**settings["mr_generation"]["instruct"], "max_long_edge_px": 64}
        source = self.root / "frame.png"
        Image.new("RGB", (101, 67), (23, 95, 171)).save(source)
        self.image = TestImage("frame", source, 101, 67, [])
        self.editor = InstructEditor(self.settings, self.root)
        self.mr = {
            "mr_id": "MR-frame-I1", "type": "instruct_edit",
            "gherkin": "Given a labeled frame, make the road look wet.",
            "parameters": {"operation": "change_weather", "instruction": "Make the road look wet."},
            "expected": {"class_change": "preserve", "annotation_rule": "retain_only_after_output_label_check"},
        }

    @staticmethod
    def fake_infer(image, instruction):
        return Image.new("RGB", image.size, (70, 92, 112)), {}

    def test_full_frame_instruction_and_original_size_without_labels(self):
        output = self.root / "edit.png"
        with patch.object(self.editor, "infer", side_effect=self.fake_infer) as inference:
            result = self.editor.edit(self.image, self.mr, output)
        processed, instruction = inference.call_args.args
        self.assertEqual(instruction, "Make the road look wet.")
        self.assertEqual(processed.size, (64, 48))
        self.assertEqual(processed.getpixel((63, 47)), (23, 95, 171))
        self.assertEqual(result["review_status"], "pending")
        self.assertTrue(result["resized_for_inference"])
        with Image.open(output) as edited:
            self.assertEqual(edited.size, (101, 67))
            self.assertEqual(edited.getpixel((100, 66)), (70, 92, 112))
        self.assertFalse(output.with_suffix(".txt").exists())

    def test_empty_instruction_rejected_and_no_change_requires_review(self):
        output = self.root / "edit.png"
        invalid = {**self.mr, "parameters": {**self.mr["parameters"], "instruction": "  "}}
        with patch.object(self.editor, "infer", side_effect=lambda image, _: (image, {})) as inference:
            with self.assertRaisesRegex(ValueError, "nonempty text instruction"):
                self.editor.edit(self.image, invalid, output)
            inference.assert_not_called()
            with self.assertRaisesRegex(InstructNeedsReview, "did not change"):
                self.editor.edit(self.image, self.mr, output)
        self.assertFalse(output.exists())

    def test_cli_routes_and_resumes_saved_selection(self):
        output = self.root / "candidates.jsonl"
        selection = output.with_suffix(".selection-I1.jsonl")
        log = selection.with_suffix(".instruct.jsonl")
        generation = {"status": "accepted", "image_id": self.image.image_id}
        selected = {"status": "selected", "image_id": self.image.image_id, "selected_mr": self.mr,
                    "candidate_pool_sha256": main.pool_digest(generation)}
        output.write_text(json.dumps(generation) + "\n", encoding="utf-8")
        selection.write_text(json.dumps(selected) + "\n", encoding="utf-8")
        argv = ["main.py", "--select", "--instruct", "--iteration", "1", "--output", str(output)]
        with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images", return_value=[self.image]),
              patch.object(main.OllamaStages, "check_models_available") as ollama,
              patch.object(InstructEditor, "infer", side_effect=self.fake_infer) as inference, patch("builtins.print")):
            self.assertEqual(main.main(), 0)
            self.assertEqual(main.main(), 0)
            inference.assert_called_once()
            self.mr["parameters"]["instruction"] = "Make the scene overcast."
            selection.write_text(json.dumps(selected) + "\n", encoding="utf-8")
            self.assertEqual(main.main(), 0)
            self.assertEqual(inference.call_count, 2)
        ollama.assert_not_called()
        records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["status"] for row in records], ["edited", "edited"])
        self.assertEqual([row["review_status"] for row in records], ["pending", "pending"])
        self.assertNotEqual(records[0]["image_path"], records[1]["image_path"])
        self.assertFalse(selection.with_suffix(".segmentation.jsonl").exists())
        self.assertFalse(selection.with_suffix(".flux.jsonl").exists())

    def test_missing_checkpoint_is_reported_without_loading_dependencies(self):
        with self.assertRaisesRegex(RuntimeError, "requires a local Diffusers checkpoint"):
            self.editor.load()
