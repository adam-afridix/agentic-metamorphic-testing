import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import main
from amt.mr_generation.ollama_generation import OllamaStages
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
