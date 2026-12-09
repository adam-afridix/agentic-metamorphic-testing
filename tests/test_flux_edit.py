"""Exercise FLUX geometry and pipeline resume without model weights or CUDA."""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import yaml
from PIL import Image

import main
from amt.mr_generation.flux_edit import EditNeedsReview, FluxEditor
from amt.mr_generation.local_checkpoint import require_diffusers_snapshot
from amt.mr_generation.model_io import trace_image, trace_models
from amt.mr_generation.segmentation import OneFormerMasks
from amt.mr_generation.visdrone_test_loader import TestImage


class FluxEditTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text())["mr_generation"]
        self.pixels = np.random.default_rng(0).integers(0, 256, (67, 101, 3), dtype=np.uint8)
        source = self.root / "frame.png"
        Image.fromarray(self.pixels).save(source)
        self.image = TestImage("frame", source, 101, 67, [])
        self.mask_path = self.root / "mask.png"
        self.mask = np.zeros((67, 101), dtype=np.uint8)
        self.mask[:9, -11:] = 255
        Image.fromarray(self.mask).save(self.mask_path)
        self.editor = FluxEditor(self.settings["flux"], self.root)

    @staticmethod
    def fake_inpaint(image, mask, prompt):
        return Image.new("RGB", image.size, (10, 20, 30)), {}

    def test_interrupted_checkpoint_identifies_missing_shards(self):
        checkpoint = self.root / "checkpoint"
        transformer = checkpoint / "transformer"
        transformer.mkdir(parents=True)
        (checkpoint / "model_index.json").write_text("{}")
        (transformer / "config.json").write_text("{}")
        first, second = "transformer-1.safetensors", "transformer-2.safetensors"
        index = transformer / "diffusion_pytorch_model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"first": first, "second": second}}))
        (transformer / first).write_bytes(b"fake shard")
        (transformer / second).touch()
        components = {"transformer": "diffusion_pytorch_model"}
        with self.assertRaisesRegex(RuntimeError, "Missing: transformer/transformer-2.safetensors"):
            require_diffusers_snapshot(checkpoint, "FLUX", components=components)
        (transformer / second).write_bytes(b"fake shard")
        require_diffusers_snapshot(checkpoint, "FLUX", components=components)

    def test_border_crop_preserves_unmasked_pixels(self):
        output = self.root / "edited.png"
        candidates = self.root / "candidates.jsonl"
        with (redirect_stdout(io.StringIO()), trace_models(candidates),
              patch.object(self.editor, "inpaint", side_effect=self.fake_inpaint) as inference):
            trace_image(self.image.image_id, self.image.image_path)
            record = self.editor.edit(self.image, self.mask_path, "Add a blue car.", output)
        padded_image, padded_mask, prompt = inference.call_args.args
        self.assertEqual(prompt, "Add a blue car.")
        self.assertEqual(padded_image.size, (112, 80))
        self.assertEqual(padded_mask.size, padded_image.size)
        self.assertEqual(np.count_nonzero(np.asarray(padded_mask)), 99)
        trace_path, = candidates.with_suffix(".model-io").glob("*/image-frame/*.json")
        trace = json.loads(trace_path.read_text())
        self.assertEqual(trace["inputs"]["prompt"], prompt)
        with Image.open(trace_path.parent / trace["inputs"]["mask"]) as saved_mask:
            np.testing.assert_array_equal(saved_mask, padded_mask)
        with Image.open(trace_path.parent / trace["output"]["image"]) as generated:
            self.assertEqual(generated.size, padded_image.size)
            self.assertEqual(generated.getpixel((0, 0)), (10, 20, 30))
        report = (trace_path.parents[1] / "index.html").read_text(encoding="utf-8")
        inputs, model_output = report.split("<h3>Output</h3>", 1)
        self.assertIn(f'src="image-frame/{trace["inputs"]["mask"]}"', inputs)
        self.assertIn(f'src="image-frame/{trace["output"]["image"]}"', model_output)
        with Image.open(output) as edited:
            pixels = np.asarray(edited)
        np.testing.assert_array_equal(pixels[self.mask == 0], self.pixels[self.mask == 0])
        self.assertTrue(np.all(pixels[self.mask == 255] == (10, 20, 30)))
        self.assertEqual(record["review_status"], "pending")

    def test_invalid_masks_fail_before_loading(self):
        invalid_masks = [Image.new("L", (101, 67), value) for value in (0, 128, 255)]
        invalid_masks.append(Image.new("L", (100, 67)))
        with patch.object(self.editor, "inpaint") as inference:
            for mask in invalid_masks:
                with self.subTest(size=mask.size, pixel=mask.getpixel((0, 0))):
                    mask.save(self.mask_path)
                    with self.assertRaises(EditNeedsReview):
                        self.editor.edit(self.image, self.mask_path, "Add a car.", self.root / "edited.png")
        inference.assert_not_called()

    def test_oversized_crop_and_unchanged_result_need_review(self):
        output = self.root / "edited.png"
        with patch.object(self.editor, "inpaint", side_effect=lambda image, *_: (image, {})):
            with self.assertRaisesRegex(EditNeedsReview, "did not change"):
                self.editor.edit(self.image, self.mask_path, "Add a car.", output)
        settings = {**self.settings["flux"], "min_crop_side_px": 32, "max_crop_side_px": 64}
        editor = FluxEditor(settings, self.root)
        with patch.object(editor, "inpaint") as inference:
            with self.assertRaisesRegex(EditNeedsReview, "crop limit"):
                editor.edit(self.image, self.mask_path, "Add a car.", output)
        inference.assert_not_called()
        self.assertFalse(output.exists())

    def test_cli_prepares_mask_then_reuses_results_and_invalidates_changed_mask(self):
        output = self.root / "candidates.jsonl"
        selected = output.with_suffix(".selection-I1.jsonl")
        segmented = selected.with_suffix(".segmentation.jsonl")
        edited = selected.with_suffix(".flux.jsonl")
        generation = {"image_id": self.image.image_id, "status": "accepted"}
        mr = {"mr_id": "MR-frame-I1", "type": "flux_masked_edit",
              "parameters": {"operation": "insert", "prompt": "Add a car."}}
        output.write_text(json.dumps(generation) + "\n")
        selected.write_text(json.dumps({"image_id": self.image.image_id, "status": "selected", "selected_mr": mr,
                                       "candidate_pool_sha256": main.pool_digest(generation)}) + "\n")
        prepared_mask = {"status": "ready", "mask_path": str(self.mask_path)}

        argv = ["main.py", "--select", "--segment", "--flux", "--iteration", "1", "--output", str(output)]
        with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images", return_value=[self.image]),
              patch.object(main.OllamaStages, "check_models_available") as ollama,
              patch.object(OneFormerMasks, "prepare", return_value=prepared_mask) as oneformer,
              patch.object(FluxEditor, "inpaint", side_effect=self.fake_inpaint) as inference,
              patch("builtins.print")):
            self.assertEqual(main.main(), 0)
            self.assertEqual(main.main(), 0)
            self.assertEqual(inference.call_count, 1)
            self.mask[20, 20] = 255
            Image.fromarray(self.mask).save(self.mask_path)
            self.assertEqual(main.main(), 0)
            self.assertEqual(inference.call_count, 2)
        ollama.assert_not_called()
        oneformer.assert_called_once()
        results = [json.loads(line) for line in edited.read_text().splitlines()]
        self.assertEqual([row["status"] for row in results], ["edited", "edited"])
        self.assertNotEqual(results[0]["image_path"], results[1]["image_path"])
        self.assertEqual(len(segmented.read_text().splitlines()), 1)

    def test_missing_checkpoint_reports_local_path_without_importing_runtime(self):
        with self.assertRaisesRegex(RuntimeError, "requires a local Diffusers checkpoint"):
            self.editor.load()
