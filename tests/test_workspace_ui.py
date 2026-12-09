"""Exercise workspace uploads and the visual parts of a recorded model call."""

import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import yaml

from amt.mr_generation.visdrone_test_loader import iter_test_images
from amt.mr_generation.workspace_results import summarize_case, write_bundle, yolo_labels
from scripts import serve_ui


class WorkspaceUITests(unittest.TestCase):
    def test_results_separate_baseline_misses_from_retained_losses_and_export_verified_labels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, edited = root / "original.png", root / "edited.png"
            Image.new("RGB", (200, 100), "black").save(original)
            Image.new("RGB", (200, 100), "gray").save(edited)
            source = [dict(instance_ref=f"frame:{i}", class_id=3, class_name="car",
                           box_xywh_norm=[.2 + i * .15, .5, .1, .12]) for i in range(3)]
            follow = [{**source[0], "box_xywh_norm": [.3, .4, .08, .11]}, source[1], source[2],
                      dict(instance_ref="auto:1", class_name="car", box_xywh_norm=[.8, .4, .1, .1])]
            detector = {"status": "potential_violation", "test_route": "recovered_mr", "detector_pair_sha256": "pair-hash",
                        "source_matches": {"frame:0": {}, "frame:2": {}}, "follow_up_matches": {"auto:1": {}},
                        "lost_instances": ["frame:0"], "out_of_scope_source_instances": ["frame:2"]}
            case = {"id": "frame", "original": "/image?path=original.png", "followUp": "/image?path=edited.png"}
            overview = summarize_case(case, detector, {"parameters": {"operation": "insert"}}, source, follow, (200, 100))
            self.assertEqual([o["id"] for o in overview["objects"] if not o["matched"]], ["frame:1"])
            self.assertEqual([o["id"] for o in overview["objects"] if o["eligible"]], ["frame:0"])
            self.assertEqual([o["id"] for o in overview["objects"] if o["lost"]], ["frame:0"])
            self.assertTrue(overview["followUpReady"])
            unverified = summarize_case(case, detector, {}, source, None, (200, 100))
            self.assertFalse(unverified["followUpReady"])
            self.assertFalse(any(o["eligible"] for o in unverified["objects"]))
            archive = io.BytesIO()
            write_bundle(archive, [(overview, {"source": original, "followUp": edited},
                                   {"source": yolo_labels(source), "followUp": yolo_labels(follow)})],
                         mode="robustness", evidence=False, run_id="run")
            with ZipFile(archive) as bundle:
                manifest = json.loads(bundle.read("manifest.json"))["cases"][0]
                self.assertEqual(manifest["pair_sha256"], "pair-hash")
                self.assertEqual(list(manifest["files"]), ["followUp"])
                labels = bundle.read(manifest["files"]["followUp"]["labels"]).decode().splitlines()
                self.assertEqual(labels[-1], "3 0.80000000 0.40000000 0.10000000 0.10000000")
                self.assertEqual(len(labels), 4)

    def test_labeled_upload_can_be_used_by_the_existing_pipeline(self):
        stream = io.BytesIO()
        Image.new("RGB", (40, 25), "#659598").save(stream, "PNG")
        data = {"image": base64.b64encode(stream.getvalue()).decode(), "labels": "\ufeff3 0.5 0.5 0.2 0.4\n"}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = root / "outputs"
            (root / "config.yaml").write_text("mr_generation:\n  dataset_root: visdrone\n", encoding="utf-8")
            with (patch.object(serve_ui, "ROOT", root), patch.object(serve_ui, "OUTPUTS", outputs),
                  patch.object(serve_ui, "UPLOADS", outputs / "uploads"),
                  patch.object(serve_ui.subprocess, "Popen") as launch, patch.object(serve_ui, "Thread")):
                upload_id = serve_ui.save_upload(data)
                dataset = serve_ui.uploaded_dataset(upload_id)
                sample, = iter_test_images(dataset)
                self.assertEqual(sample.instances[0]["class_name"], "car")
                self.assertEqual((sample.width, sample.height), (40, 25))
                self.assertIn("/image?", serve_ui.image_url(str(sample.image_path)))
                with self.assertRaisesRegex(ValueError, "Invalid YOLO"):
                    serve_ui.save_upload({**data, "labels": "3 0.5 0.5 NaN 0.4\n"})
                with self.assertRaisesRegex(ValueError, "identifier"):
                    serve_ui.uploaded_dataset("../config.yaml")

                workspace = object.__new__(serve_ui.Workspace)
                workspace.launch("full", 1, dataset)
                manifest = json.loads((workspace.run_folder / "run.json").read_text())
                snapshot = yaml.safe_load((workspace.run_folder / "config.yaml").read_text())
                self.assertEqual(manifest["upload"], upload_id)
                self.assertEqual(snapshot["mr_generation"]["dataset_root"], dataset.relative_to(root).as_posix())
                self.assertIn("--config", launch.call_args.args[0])

    def test_trace_reports_actual_model_images_and_segmentation_preview(self):
        with TemporaryDirectory() as directory:
            outputs = Path(directory)
            trace = outputs / "candidates.model-io" / "run-example"
            folder = trace / "image-frame"
            folder.mkdir(parents=True)
            output_image = folder / "001-flux.output.png"
            Image.new("RGB", (25, 21), "tan").save(output_image)
            labels = folder / "002-segment.output-label-map.npy"
            np.save(labels, np.array([[-1, 2], [5, 5]], dtype=np.int32))
            calls = [
                ("FLUX Fill", "flux", {}, {"image": output_image.name}),
                ("OneFormer segmentation", "oneformer", {}, {"label_map": labels.name}),
                ("YOLO object detection", "yolo", {"follow_up_image": output_image.name},
                 {"follow_up_predictions": [{"box_xyxy_norm": [.1, .2, .3, .4], "confidence": .9}]}),
                ("scene description", "qwen", {}, {"scene_summary": "One parked car."}),
            ]
            for ordinal, (stage, model, inputs, output) in enumerate(calls, 1):
                (folder / f"{ordinal:03}-call.json").write_text(
                    json.dumps({"kind": "model", "stage": stage, "model": model, "inputs": inputs, "output": output}),
                    encoding="utf-8",
                )
            with patch.object(serve_ui, "OUTPUTS", outputs):
                panels = serve_ui.trace_calls(trace, "frame")
                self.assertIn(output_image.name, panels[0]["visuals"][0]["url"])
                self.assertTrue(panels[1]["visuals"][0]["url"].endswith("?preview=labels"))
                self.assertEqual(panels[2]["visuals"][0]["boxes"][0]["box_xyxy_norm"], [.1, .2, .3, .4])
                self.assertEqual(panels[3]["summary"], "One parked car.")
                self.assertFalse(panels[3]["visuals"])
                with Image.open(io.BytesIO(serve_ui.label_map_png(labels, labels.stat().st_mtime_ns))) as preview:
                    self.assertEqual(preview.size, (2, 2))
                    self.assertNotEqual(preview.getpixel((0, 0)), preview.getpixel((1, 0)))
