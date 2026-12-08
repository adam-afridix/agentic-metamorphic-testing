from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

import main
from amt.mr_generation.automatic_review import AutomaticReview, InsufficientEvidence
from amt.mr_generation.records import SelectionDecision
from amt.mr_generation.segmentation import MaskNeedsReview, OneFormerMasks
from amt.mr_generation.visdrone_test_loader import TestImage


class AutomaticReviewTests(TestCase):
    def test_alternate_mr_stops_on_first_conclusive_yolo_violation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = TestImage("frame", root / "frame.png", 100, 100, [])
            original = {"candidate_index": "1", "selected_mr": {"type": "flux_masked_edit"}}
            candidates = [
                {"mr_id": str(index), "type": "code_image",
                 "gherkin": "Given an image, flip it and verify retained object boxes.",
                 "parameters": {"operation": operation},
                 "expected": {"class_change": "preserve", "annotation_rule": "Move boxes with the flip."}}
                for index, operation in [(2, "horizontal_flip"), (3, "vertical_flip")]
            ]
            (root / "candidates.jsonl").write_text(json.dumps({
                "status": "accepted", "image_id": image.image_id, "retrieved_mr_ids": [], "candidates": candidates,
            }) + "\n")
            selection = root / "candidates.selection-I1.jsonl"
            settings = {"ollama_host": "http://127.0.0.1:11434", "timeout_s": 10,
                        "selector": {"num_ctx": 4096, "model": "selector"}}
            args = Namespace(execute_code=True, flux=True, instruct=True)
            reviewer = Mock(options={"max_candidates": 3, "max_edit_attempts": 2})

            def finish_validation(_args, _settings, _dataset, _output, staged_selection, **_kwargs):
                stage = staged_selection.with_suffix(".validation-summary.jsonl")
                stage.write_text('{"image_id":"frame","status":"pass"}\n')

            def record_violation(_image, _mr, _edit, _gate, _review, _settings, record, *_args):
                record.update(status="potential_violation", reason="One source match was lost")

            with (patch.object(main.OllamaStages, "select_candidate", return_value=SelectionDecision(
                      selected_candidate_id="A", reason="The flip preserves objects.")) as select,
                  patch.object(main, "run_pipeline", side_effect=finish_validation) as run,
                  patch.object(main, "evaluate_saved_edit", side_effect=record_violation)):
                result, attempts = main.recover_selected_edit(image, root, selection, settings, args,
                    {"image_id": image.image_id, "iteration": 1}, original, False, Mock(), reviewer)
            self.assertEqual(result["test_route"], "recovered_mr")
            self.assertEqual(result["status"], "potential_violation")
            self.assertEqual(len(attempts), 1)
            self.assertEqual(select.call_count, 1)
            self.assertEqual(run.call_count, 1)

    def test_mask_retries_a_crop_and_returns_full_image_coordinates(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "frame.png"
            Image.new("RGB", (100, 100)).save(source)
            target = {"instance_ref": "frame:0", "class_name": "car", "box_xywh_norm": [0.5, 0.5, 0.2, 0.2]}
            frame = TestImage("frame", source, 100, 100, [target])
            recovery = Mock(options={"mask_crop_scales": [1, 2.5], "relaxed_mask_iou": 0.35})
            segmenter = OneFormerMasks({"checkpoint_dir": "oneformer", "target_box_iou_threshold": 0.5,
                                       "target_box_iou_margin": 0.1}, main.PROJECT_ROOT, recovery)
            segmenter.label_ids = {"car": 1}
            grid = np.zeros((84, 84), dtype=int)
            grid[32:52, 32:52] = 1
            outputs = [{"segmentation": None}, {"segmentation": SimpleNamespace(numpy=lambda: grid),
                       "segments_info": [{"label_id": 1, "score": 0.9, "id": 1}]}]
            with patch.object(segmenter, "predict", side_effect=outputs) as predict:
                mask, details = segmenter.instance_mask(frame, target)
            self.assertEqual(predict.call_count, 2)
            self.assertEqual(mask.shape, (100, 100))
            self.assertTrue(mask[40:60, 40:60].all())
            self.assertEqual(int(mask.sum()), 400)
            self.assertEqual(details["target_box_iou"], 1.0)
            recovery.confirm_mask.assert_not_called()

            grid[32:52, 32:52] = 0
            grid[32:52, 32:40] = 1
            recovery.confirm_mask.return_value = False
            with self.assertRaisesRegex(MaskNeedsReview, "did not corroborate"):
                segmenter.match_target(frame, target, outputs[1], (8, 8, 92, 92))
            recovery.confirm_mask.assert_called_once()

    def test_insertion_requires_independent_box_and_unchanged_protected_pixels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, follow, mask = (root / name for name in ("source.png", "follow.png", "mask.png"))
            original = Image.new("RGB", (32, 32))
            original.save(source)
            edited = original.copy()
            ImageDraw.Draw(edited).rectangle((18, 18, 22, 22), fill="white")
            edited.save(follow)
            region = Image.new("L", (32, 32))
            ImageDraw.Draw(region).rectangle((16, 16, 24, 24), fill=255)
            region.save(mask)
            source_object = {"instance_ref": "frame:0", "class_name": "car", "box_xywh_norm": [0.2, 0.2, 0.1, 0.1]}
            image = TestImage("frame", source, 32, 32, [source_object])
            mr = {"mr_id": "mr", "type": "flux_masked_edit",
                  "parameters": {"operation": "insert", "class_name": "car", "count": 1}}
            reviewer = AutomaticReview(root, {"automatic_recovery": {}, "grounding_dino": {"crop_padding_px": 4}})
            with (patch.object(reviewer, "boxes", return_value=[((18, 18, 23, 23), 0.9)]),
                  patch.object(reviewer, "check_added_object", return_value={"verifier": "test"}) as confirm):
                labels = reviewer.derive(image, mr, follow, mask, "pair-digest")
                confirm.assert_called_once()
                self.assertEqual(labels["status"], "approved")
                self.assertEqual(labels["annotations"][0], source_object)
                self.assertEqual(labels["annotations"][1]["instance_ref"], "auto:1")
                edited.putpixel((0, 0), (255, 255, 255))
                edited.save(follow)
                with self.assertRaisesRegex(InsufficientEvidence, "outside the edit mask"):
                    reviewer.derive(image, mr, follow, mask, "different-digest")
