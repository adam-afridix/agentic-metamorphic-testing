import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import main
from amt.mr_generation.ollama_generation import OllamaStages
from amt.mr_generation.records import CandidateMR, validate_generated_candidate
from amt.mr_generation.reference_documents import load_references
from amt.mr_generation.visdrone_test_loader import TestImage


class OllamaGenerationTests(TestCase):
    def test_generation_retries_with_crop_validation_feedback(self):
        stage = OllamaStages(host="http://localhost:11434", model="qwen3:8b-q8_0",
                             timeout_s=10, num_ctx=8192)
        image = TestImage("frame", Path("frame.jpg"), 100, 100, [])
        refs = load_references(main.PROJECT_ROOT)
        parameters = {
            "operation": "crop", "x": 0, "y": 0, "width": 50, "height": 50,
            "partial_box_policy": "filter",
        }
        proposal = {"image_id": image.image_id, "candidates": [{
            "mr_id": "1", "type": "code_image", "parameters": parameters,
            "gherkin": "Given an image, when cropped, then translate the remaining boxes.",
            "expected": {"class_change": "preserve", "annotation_rule": "Translate kept boxes."},
        }]}
        invalid = json.dumps(proposal)
        parameters["partial_box_policy"] = "exclude"
        corrected = json.dumps(proposal["candidates"][0])
        with patch.object(stage, "_chat", side_effect=[invalid, corrected]) as chat:
            candidates = stage.generate_candidates(
                image, "No annotated objects.", refs, {}, single_candidate=True, release_model=True,
            )
        self.assertEqual(candidates[0].parameters["partial_box_policy"], "exclude")
        self.assertEqual(chat.call_count, 2)
        correction = chat.call_args.args[0][-1]["content"]
        self.assertIn("partial_box_policy must be 'exclude' or 'clip_and_keep'", correction)

    def test_generation_stops_after_the_fifth_invalid_response(self):
        stage = OllamaStages(host="http://localhost:11434", model="qwen3:8b-q8_0",
                             timeout_s=10, num_ctx=8192)
        image = TestImage("frame", Path("frame.jpg"), 100, 100, [])
        refs = load_references(main.PROJECT_ROOT)
        with patch.object(stage, "_chat", return_value="invalid JSON") as chat:
            with self.assertRaisesRegex(ValueError, "after 5 attempts"):
                stage.generate_candidates(image, "No annotated objects.", refs, {}, single_candidate=True)
        self.assertEqual(chat.call_count, 5)
        self.assertIn("attempt 5/5", chat.call_args.kwargs["stage"])


    def test_generated_fields_depend_on_type_and_operation(self):
        image = TestImage("frame", Path("frame.jpg"), 100, 100,
                          [{"instance_ref": "frame:0", "class_name": "car"}])
        common = {"mr_id": "1", "gherkin": "Given a road, when edited, then check the relevant boxes."}
        flux = {"prompt": "Edit only the masked object.", "class_name": "car",
                "clip_before": "A car on the road", "clip_after": "An empty patch of road"}
        cases = (
            ("code_image", {"operation": "horizontal_flip"}, "preserve", None),
            ("code_image", {"operation": "resize", "scale_x": 2, "scale_y": 2}, "preserve", "target_width"),
            ("flux_masked_edit", {**flux, "operation": "remove"}, "remove", "parameters.target_ref"),
            ("flux_masked_edit", {**flux, "operation": "remove", "target_ref": "wrong:0"}, "remove", "existing annotation"),
            ("flux_masked_edit", {**flux, "operation": "insert", "count": 1}, "add", "parameters.placement"),
            ("flux_masked_edit", {**flux, "operation": "replace", "target_ref": "frame:0", "count": 2}, "specified", "count 1"),
            ("flux_masked_edit", {**flux, "operation": "replace", "target_ref": "frame:0", "count": 1,
                                  "class_name": "bus"}, "specified", None),
            ("instruct_edit", {"operation": "change_weather", "instruction": "Add rain"}, "preserve", "clip_after"),
            ("video_sequence", {"operation": "change_scene_condition"}, "preserve", "ineligible"),
        )
        for kind, parameters, class_change, error in cases:
            with self.subTest(kind=kind, parameters=parameters):
                mr = CandidateMR.model_validate({**common, "type": kind, "parameters": parameters,
                                                 "expected": {"class_change": class_change, "annotation_rule": "Check boxes."}})
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        validate_generated_candidate(mr, image, 1)
                else:
                    validate_generated_candidate(mr, image, 1)
