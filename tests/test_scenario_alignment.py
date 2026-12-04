"""Check multiple-image requests, strict verdicts, and saved-case validation."""

import base64
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml
from PIL import Image

import main
from amt.mr_generation.ollama_generation import OllamaStages
from amt.mr_generation.scenario_alignment import mask_bounds_normalized, scenario_messages
from amt.mr_generation.visdrone_test_loader import TestImage


class ScenarioAlignmentTests(TestCase):
    def test_formats_fenced_json_response(self):
        stage = OllamaStages(host="http://localhost:11434", model="qwen3-vl:8b-instruct",
                             timeout_s=10, num_ctx=8192, show_model_output=True)
        reply = '```json\n{"scenario_alignment":"pass","reason":"Same scene."}\n```'
        output = StringIO()
        with patch("urllib.request.urlopen") as request, redirect_stdout(output):
            response = request.return_value.__enter__.return_value
            response.read.return_value = json.dumps({"message": {"content": reply}}).encode()
            verdict = stage.assess_scenario_alignment(
                scenario_messages({"type": "code_image", "gherkin": "Preserve the scene.",
                                   "parameters": {"operation": "grayscale"}}, None),
                source_image="first", follow_up_image="second",
            )
        self.assertEqual(verdict.scenario_alignment, "pass")
        self.assertIn("[scenario alignment] qwen3-vl:8b-instruct", output.getvalue())
        self.assertIn('  "reason": "Same scene."', output.getvalue())

    def test_ollama_receives_ordered_images_and_schema(self):
        stage = OllamaStages(host="http://localhost:11434", model="qwen3-vl:8b-instruct",
                             timeout_s=10, num_ctx=8192)
        messages = scenario_messages({"type": "flux_masked_edit",
                                      "gherkin": "Given a road, remove an annotated car.",
                                      "parameters": {"operation": "remove"}}, [0.1, 0.2, 0.3, 0.4])
        replies = [{"scenario_alignment": status, "reason": "Visible evidence."}
                   for status in ("pass", "fail", "needs_review", "unknown")]
        with patch("urllib.request.urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.read.side_effect = [json.dumps({"message": {"content": json.dumps(reply)}}).encode()
                                         for reply in replies]
            for status in ("pass", "fail", "needs_review"):
                result = stage.assess_scenario_alignment(messages, source_image="first", follow_up_image="second")
                self.assertEqual(result.scenario_alignment, status)
            with self.assertRaisesRegex(ValueError, "Invalid scenario alignment"):
                stage.assess_scenario_alignment(messages, source_image="first", follow_up_image="second")
        body = json.loads(request.call_args.args[0].data)
        user_message = body["messages"][-1]
        self.assertEqual(user_message["images"], ["first", "second"])
        self.assertEqual(json.loads(user_message["content"])["edit_region_xyxy_normalized"], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(body["format"]["properties"]["scenario_alignment"]["enum"],
                         ["pass", "fail", "needs_review"])
        self.assertEqual(body["keep_alive"], 0)
        self.assertNotIn("images", messages[-1])

    def test_saved_pairs_route_cache_and_skip_stale_edits(self):
        configuration = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        settings = configuration["mr_generation"]
        settings.setdefault("instruct", {"model": "test-instruct"})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "candidates.jsonl"
            selection_path = output.with_suffix(".selection-I1.jsonl")
            selection_rows = []
            frames = []
            expected_verdicts = ["pass", "fail", "needs_review"]
            for index, (mr_type, suffix) in enumerate((("code_image", ".code"), ("flux_masked_edit", ".flux"),
                                                       ("instruct_edit", ".instruct"))):
                image_id = f"frame{index}"
                source, follow_up = root / f"{image_id}.png", root / f"{image_id}-edit.png"
                Image.new("RGB", (20, 10), (index, 21, 32)).save(source)
                Image.new("RGB", (20, 10), (index, 121, 132)).save(follow_up)
                image = TestImage(image_id, source, 20, 10, [])
                frames.append(image)
                mr = {"mr_id": f"MR-{image_id}-I1", "type": mr_type,
                      "gherkin": "Given a scene, apply the selected edit.", "parameters": {"operation": "edit"}}
                selection_rows.append({"image_id": image_id, "iteration": 1, "status": "selected", "selected_mr": mr})
                record = {"image_id": image_id, "mr_id": mr["mr_id"], "image_path": str(follow_up),
                          "status": "executed" if mr_type == "code_image" else "edited"}
                if mr_type == "flux_masked_edit":
                    mask = root / "mask.png"
                    pixels = Image.new("L", (20, 10))
                    pixels.paste(255, (2, 2, 8, 6))
                    pixels.save(mask)
                    self.assertEqual(mask_bounds_normalized(mask, (20, 10)), [0.1, 0.2, 0.4, 0.6])
                    record.update(mask_path=str(mask), input_sha256=main.flux_input_digest(image, mr, mask, settings["flux"]))
                else:
                    stage = "code_image" if mr_type == "code_image" else "instruct"
                    record["input_sha256"] = main.image_edit_input_digest(image, mr, settings[stage])
                if mr_type == "code_image":
                    labels = follow_up.with_suffix(".txt")
                    labels.touch()
                    record["label_path"] = str(labels)
                selection_path.with_suffix(f"{suffix}.jsonl").write_text(json.dumps(record) + "\n")
            selection_path.write_text("".join(json.dumps(row) + "\n" for row in selection_rows))

            def reply(request, timeout):
                payload = json.loads(request.data)
                first, second = payload["messages"][-1]["images"]
                with Image.open(BytesIO(base64.b64decode(first))) as original:
                    index, green, _ = original.getpixel((0, 0))
                    self.assertEqual(green, 21)
                with Image.open(BytesIO(base64.b64decode(second))) as result:
                    self.assertEqual(result.getpixel((0, 0)), (index, 121, 132))
                verdict = {"scenario_alignment": expected_verdicts[index], "reason": "Test evidence."}
                return BytesIO(json.dumps({"message": {"content": json.dumps(verdict)}}).encode())

            argv = ["main.py", "--validate-scenario", "--iteration", "1", "--output", str(output)]
            with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images", return_value=frames),
                  patch.object(yaml, "safe_load", return_value=configuration),
                  patch("urllib.request.urlopen", side_effect=reply) as ollama, patch("builtins.print") as printer):
                self.assertEqual(main.main(), 0)
                self.assertEqual(main.main(), 0)
                self.assertEqual(ollama.call_count, 3)
                selection_rows[0]["selected_mr"]["parameters"]["operation"] = "different_edit"
                selection_path.write_text("".join(json.dumps(row) + "\n" for row in selection_rows))
                self.assertEqual(main.main(), 0)
                self.assertEqual(ollama.call_count, 3)
                self.assertEqual(printer.call_args.args[0]["scenario_alignment"]["missing_or_stale_edit"], 1)
            log = selection_path.with_suffix(".scenario-alignment.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line)["status"] for line in log], expected_verdicts)
            self.assertFalse(output.exists())
