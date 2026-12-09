import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

import main
from amt.mr_generation.ollama_generation import OllamaStages
from amt.mr_generation.reference_documents import load_references
from amt.mr_generation.visdrone_test_loader import TestImage


class ModelIOTests(TestCase):
    def test_cli_traces_calls_for_two_images_and_preserves_attachments_and_errors(self):
        refs = load_references(main.PROJECT_ROOT)
        proposal = {
            "mr_id": "1", "type": "code_image", "parameters": {"operation": "horizontal_flip"},
            "gherkin": "Given a frame, when flipped, then reflect the boxes.",
            "expected": {"class_change": "preserve", "annotation_rule": "Reflect the boxes."},
        }
        retrieval = json.dumps({"mr_ids": list(refs.predefined.entries)[:4]})

        def scene(image_id):
            return json.dumps({"image_id": image_id, "scene_summary": "Street <script>alert(1)</script>",
                               "object_layout": "Parked car", "visual_conditions": "Daylight",
                               "test_considerations": ["Keep the car visible"], "uncertainties": []})

        responses = [
            scene("first"), retrieval, "malformed proposal", "```json\n" + json.dumps(proposal) + "\n```",
            json.dumps(proposal), json.dumps(proposal),
            scene("second"), retrieval, RuntimeError("test model unavailable"),
            json.dumps(proposal), json.dumps(proposal),
        ]
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as terminal:
            root = Path(directory)
            source = root / "source.jpg"
            Image.new("RGB", (16, 16)).save(source)
            images = [TestImage(image_id, source, 16, 16, []) for image_id in ("first", "second", "third")]
            output_path = root / "candidates.jsonl"
            args = ["main.py", "--limit", "2", "--show-model-io", "--output", str(output_path)]
            with (patch("sys.argv", args), patch.object(main, "iter_test_images", return_value=iter(images)),
                  patch.object(OllamaStages, "check_models_available"),
                  patch.object(OllamaStages, "_request_chat", side_effect=responses)):
                self.assertEqual(main.main(), 1)

            run, = output_path.with_suffix(".model-io").iterdir()
            self.assertEqual({folder.name for folder in run.iterdir() if folder.is_dir()},
                             {"image-first", "image-second"})
            first, second = run / "image-first", run / "image-second"
            first_records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(first.glob("*.json"))]
            second_records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(second.glob("*.json"))]
            self.assertEqual(sum(record["kind"] == "model" for record in first_records), 6)
            self.assertEqual(sum(record["kind"] == "model" for record in second_records), 5)
            self.assertEqual(first_records[0]["stage"], "VisDrone input")
            first_events = [record for record in first_records if record["kind"] == "pipeline"]
            parsing = [record["output"] for record in first_events if record["stage"] == "MR proposal parsing"]
            self.assertEqual([item["status"] for item in parsing], ["rejected", "accepted", "accepted", "accepted"])
            fenced, = [record for record in first_records if record.get("response_text", "").startswith("```")]
            self.assertEqual(fenced["output"], proposal)
            self.assertEqual(first_events[-1]["output"]["status"], "accepted")
            self.assertEqual(second_records[-1]["output"]["status"], "error")
            call_path = next(first.glob("*scene-description.json"))
            call = json.loads(call_path.read_text(encoding="utf-8"))
            self.assertEqual(call["output"]["scene_summary"], "Street <script>alert(1)</script>")
            messages = call["inputs"]["messages"]
            self.assertTrue(messages[0]["content"])
            prompt = (first / call["inputs"]["prompt_file"]).read_text(encoding="utf-8")
            self.assertIn(messages[0]["content"], prompt)
            self.assertEqual((first / messages[-1]["images"][0]).read_bytes(), source.read_bytes())
            calls = [json.loads(path.read_text(encoding="utf-8")) for path in second.glob("*.json")]
            failure, = [call for call in calls if "error" in call]
            self.assertIn("MR generation", failure["stage"])
            self.assertTrue(failure["inputs"]["messages"])
            self.assertEqual(failure["error"]["message"], "test model unavailable")
            self.assertIsNone(failure["output"])
            self.assertIn(str(call_path), terminal.getvalue())

            report_path = run / "index.html"
            report = report_path.read_text(encoding="utf-8")
            self.assertIn(str(report_path), terminal.getvalue())
            self.assertEqual(report.count('<details class="call"'), len(first_records) + len(second_records))
            self.assertIn(f"first ({len(first_records)})", report)
            self.assertIn(f"second ({len(second_records)})", report)
            self.assertIn("Exact response text", report)
            self.assertIn("MR proposal parsing", report)
            self.assertIn(f'href="image-first/{call_path.name}"', report)
            self.assertIn(f'src="image-first/{messages[-1]["images"][0]}"', report)
            self.assertIn("Prompt messages", report)
            self.assertIn("Street &lt;script&gt;alert(1)&lt;/script&gt;", report)
            self.assertNotIn("<script>", report)
            self.assertIn("test model unavailable", report)
