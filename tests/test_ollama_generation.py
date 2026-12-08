import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import main
from amt.mr_generation.generation_schema import generation_schema
from amt.mr_generation.ollama_generation import OllamaStages
from amt.mr_generation.records import CandidateMR, SelectionDecision, validate_generated_candidate
from amt.mr_generation.reference_documents import load_references
from amt.mr_generation.visdrone_test_loader import TestImage


class OllamaGenerationTests(TestCase):
    def test_ensemble_rotates_prompt_goals_across_all_generators(self):
        image = TestImage("frame", Path("frame.jpg"), 100, 100, [])
        candidate = CandidateMR.model_validate(
            {"mr_id": "1", "type": "code_image", "gherkin": "Given a road, flip it and preserve the labeled boxes.",
             "parameters": {"operation": "horizontal_flip"},
             "expected": {"class_change": "preserve", "annotation_rule": "Mirror all boxes."}})
        analysis = Mock()
        analysis.retrieve_mrs.return_value = {}
        generators = [Mock(model=name) for name in ("qwen", "gemma", "kimi")]
        for generator in generators:
            generator.generate_candidates.return_value = [candidate]
        coverage = {"conclusive_pairs_by_edit_type": {"code_image": 1}}
        for offset in range(3):
            main.generate_pool(image, Mock(), analysis, generators, include_image=False, ensemble=True,
                               coverage_summary=coverage, goal_offset=offset)
        assigned = [[call.kwargs["goal"] for call in generator.generate_candidates.call_args_list]
                    for generator in generators]
        self.assertEqual(assigned, [["failure_follow_up", "coverage", "comparison"],
                                    ["coverage", "comparison", "failure_follow_up"],
                                    ["comparison", "failure_follow_up", "coverage"]])

    def test_detector_coverage_sends_all_eligible_edit_types_to_the_selector(self):
        candidates = [
            {"mr_id": "1", "type": "code_image", "gherkin": "Given an image, when rotated, then rotate its boxes.",
             "parameters": {"operation": "rotate", "angle_degrees": 5, "border_policy": "constant"},
             "expected": {"class_change": "preserve", "annotation_rule": "Rotate the boxes."}},
            {"mr_id": "2", "type": "flux_masked_edit", "gherkin": "Given a clear road, insert a car and label it.",
             "parameters": {"operation": "insert", "class_name": "car", "count": 1, "prompt": "Add one parked car.",
                            "placement": "select_clear_region", "clip_before": "Road", "clip_after": "Car on road"},
             "expected": {"class_change": "add", "annotation_rule": "Add a box for the inserted car."}},
            {"mr_id": "3", "type": "instruct_edit", "gherkin": "Given a road, add rain and retain the labels.",
             "parameters": {"operation": "change_weather", "instruction": "Add rain.",
                            "clip_before": "Dry road", "clip_after": "Rainy road"},
             "expected": {"class_change": "preserve", "annotation_rule": "Retain the labels."}},
        ]
        image = TestImage("frame", Path("frame.jpg"), 100, 100, [])
        with TemporaryDirectory() as directory:
            output = Path(directory) / "candidates.jsonl"
            output.write_text(json.dumps({"status": "accepted", "image_id": image.image_id,
                                          "retrieved_mr_ids": [], "candidates": candidates}) + "\n")
            argv = ["main.py", "--select", "--execute-code", "--test-detector", "--iteration", "1",
                    "--output", str(output)]
            with (patch("sys.argv", argv), patch.object(main, "iter_test_images", return_value=[image]),
                  patch.object(main, "run_saved_validations", return_value=0),
                  patch.object(OllamaStages, "check_models_available"),
                  patch.object(OllamaStages, "select_candidate", return_value=SelectionDecision(
                      selected_candidate_id=None, reason="No valid edit for this test fixture.")) as select,
                  patch("builtins.print")):
                self.assertEqual(main.main(), 0)
            messages, ids = select.call_args.args
            offered = json.loads(messages[1]["content"])["candidates"]
            self.assertEqual({row["type"] for row in offered}, {row["type"] for row in candidates})
            self.assertEqual(ids, [row["candidate_id"] for row in offered])

    def test_selection_constrains_string_choices_and_accepts_json_null(self):
        stage = OllamaStages(host="http://localhost:11434", model="qwen3:14b-q8_0",
                             timeout_s=10, num_ctx=8192)
        with patch.object(stage, "_chat", return_value='{"selected_candidate_id":null,"reason":"No viable edit."}') as chat:
            decision = stage.select_candidate([], ["A", "C"])
        self.assertIsNone(decision.selected_candidate_id)
        self.assertEqual(chat.call_args.args[1]["properties"]["selected_candidate_id"], {
            "anyOf": [{"type": "string", "enum": ["A", "C"]}, {"type": "null"}],
        })

    def test_generation_schema_separates_flux_operations(self):
        image = TestImage("frame", Path("frame.jpg"), 100, 100, [
            {"instance_ref": "frame:10", "class_name": "motor"},
            {"instance_ref": "frame:11", "class_name": "car"},
        ])
        schema = generation_schema(image, single_candidate=True)
        variants = {item["properties"]["expected"]["properties"]["class_change"]["const"]: item["properties"]
                    for item in schema["anyOf"]}
        removal = variants["remove"]["parameters"]["anyOf"]
        motorcycle = next(variant for variant in removal if variant["properties"]["class_name"] == {"const": "motor"})
        self.assertEqual(motorcycle["properties"]["target_ref"], {"enum": ["frame:10"]})
        self.assertFalse(motorcycle["additionalProperties"])
        self.assertNotIn("class_id", motorcycle["properties"])
        self.assertNotIn("count", motorcycle["properties"])
        self.assertNotIn("placement", motorcycle["properties"])
        self.assertIn("placement", variants["add"]["parameters"]["required"])
        empty = TestImage("empty", Path("empty.jpg"), 100, 100, [])
        batch = generation_schema(empty, single_candidate=False)
        self.assertEqual(batch["properties"]["image_id"], {"const": "empty"})
        self.assertEqual(len(batch["properties"]["candidates"]["items"]["anyOf"]), 3)

        coverage = generation_schema(image, single_candidate=True, prefer_automatic_oracle=True)
        code = next(item["properties"]["parameters"]["anyOf"] for item in coverage["anyOf"]
                    if item["properties"]["type"]["const"] == "code_image")
        operations = {entry["properties"]["operation"]["const"]: entry["properties"] for entry in code}
        self.assertEqual(operations["rotate"]["border_policy"], {"const": "constant"})
        self.assertEqual(operations["crop"]["partial_box_policy"], {"const": "clip_and_keep"})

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
        self.assertEqual(chat.call_args.args[0][-2], {"role": "assistant", "content": invalid})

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
