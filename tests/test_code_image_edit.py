"""Check deterministic edit pixels, annotation geometry, and CLI resume."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import main
from amt.mr_generation.code_image_edit import execute_code_image
from amt.mr_generation.records import CODE_OPS
from amt.mr_generation.visdrone_test_loader import TestImage


def selected_mr(operation, **parameters):
    return {"mr_id": "MR-frame-I1", "type": "code_image",
            "gherkin": "Given a labeled frame, apply the selected operation.",
            "parameters": {"operation": operation, **parameters},
            "expected": {"class_change": "preserve", "annotation_rule": "follow_the_operation"}}


class CodeImageEditTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pixels = np.zeros((40, 60, 3), dtype=np.uint8)
        self.pixels[8:16, 12:24] = (255, 75, 20)
        source = self.root / "frame.png"
        Image.fromarray(self.pixels).save(source)
        instance = {"instance_ref": "frame:0", "class_id": 3, "class_name": "car",
                    "box_xywh_norm": [0.3, 0.3, 0.2, 0.2]}
        self.image = TestImage("frame", source, 60, 40, [instance])
        self.settings = {"seed": 0, "max_output_pixels": 100000}

    def execute(self, operation, **parameters):
        mr = selected_mr(operation, **parameters)
        digest = main.image_edit_input_digest(self.image, mr, self.settings)
        return execute_code_image(self.image, mr, self.settings, digest, self.root / f"{operation}.png")

    def test_flip_and_resize_align_pixels_and_labels(self):
        flips = (("horizontal_flip", [0.7, 0.3, 0.2, 0.2], self.pixels[:, ::-1]),
                 ("vertical_flip", [0.3, 0.7, 0.2, 0.2], self.pixels[::-1]))
        for operation, box, pixels in flips:
            with self.subTest(operation=operation):
                result = self.execute(operation)
                np.testing.assert_allclose(result["annotations"][0]["box_xywh_norm"], box)
                with Image.open(result["image_path"]) as image:
                    np.testing.assert_array_equal(image, pixels)
                self.assertEqual(result["annotations"][0]["instance_ref"], "frame:0")
        resize = self.execute("resize", target_width=120, target_height=20)
        self.assertEqual(resize["image_size_wh"], [120, 20])
        np.testing.assert_allclose(resize["annotations"][0]["box_xywh_norm"], [0.3, 0.3, 0.2, 0.2])

    def test_crop_clips_or_excludes_partial_box_and_drops_outside_box(self):
        self.image.instances.append({**self.image.instances[0], "instance_ref": "frame:1",
                                     "box_xywh_norm": [0.8, 0.5, 0.1, 0.1]})
        crop = {"x": 18, "y": 0, "width": 22, "height": 20}
        kept = self.execute("crop", **crop, partial_box_policy="clip_and_keep")
        self.assertEqual([item["status"] for item in kept["annotations"]], ["clipped", "outside"])
        np.testing.assert_allclose(kept["annotations"][0]["box_xywh_norm"], [3 / 22, 0.6, 6 / 22, 0.4])
        self.assertEqual(len(Path(kept["label_path"]).read_text().splitlines()), 1)
        excluded = self.execute("crop", **crop, partial_box_policy="exclude")
        self.assertEqual(excluded["annotations"][0]["status"], "excluded_partial")
        self.assertEqual(excluded["review_status"], "pending")
        self.assertEqual(Path(excluded["label_path"]).read_text(), "")

    def test_rotation_and_translation(self):
        rotation = self.execute("rotate", angle_degrees=10, border_policy="constant")
        radians = np.deg2rad(10)
        cosine, sine = np.cos(radians), np.sin(radians)
        expected_box = [(30 - 12 * cosine - 8 * sine) / 60, (20 + 12 * sine - 8 * cosine) / 40,
                        (12 * cosine + 8 * sine) / 60, (12 * sine + 8 * cosine) / 40]
        np.testing.assert_allclose(rotation["annotations"][0]["box_xywh_norm"], expected_box)
        with Image.open(rotation["image_path"]) as image:
            ys, xs = np.nonzero(np.asarray(image)[:, :, 0] >= 128)
        np.testing.assert_allclose([xs.mean() + 0.5, ys.mean() + 0.5],
                                   np.array(expected_box[:2]) * [60, 40], atol=0.5)

        translation = self.execute("translate", offset_x=-18, offset_y=3, border_policy="constant")
        self.assertEqual(translation["annotations"][0]["status"], "clipped")
        np.testing.assert_allclose(translation["annotations"][0]["box_xywh_norm"], [0.05, 0.375, 0.1, 0.2])
        reflected = self.execute("translate", offset_x=1, offset_y=0, border_policy="reflect")
        self.assertEqual(reflected["review_status"], "pending")

    def test_all_appearance_operations_preserve_labels_and_noise_repeats(self):
        values = {"brightness": {"factor": 0.7}, "contrast": {"factor": 0.7},
                  "saturation": {"factor": 0.7}, "grayscale": {}, "gaussian_blur": {"kernel_size": 5},
                  "gaussian_noise": {"standard_deviation": 5}, "jpeg_compression": {"quality": 45}}
        self.assertEqual(set(values) | {"horizontal_flip", "vertical_flip", "resize", "crop",
                                       "rotate", "translate"}, set(CODE_OPS))
        for operation, parameters in values.items():
            with self.subTest(operation=operation):
                result = self.execute(operation, **parameters)
                self.assertEqual(Path(result["label_path"]).read_text(), "3 0.3 0.3 0.2 0.2\n")
                with Image.open(result["image_path"]) as image:
                    self.assertFalse(np.array_equal(image, self.pixels))
        noise = self.execute("gaussian_noise", standard_deviation=5)
        pixels = Path(noise["image_path"]).read_bytes()
        repeat = self.execute("gaussian_noise", standard_deviation=5)
        self.assertEqual(noise["seed"], repeat["seed"])
        self.assertEqual(pixels, Path(repeat["image_path"]).read_bytes())

    def test_invalid_offsets_and_huge_resize_fail_before_writing(self):
        with self.assertRaisesRegex(ValueError, "offset_x must be an integer"):
            self.execute("translate", offset_x=0.5, offset_y=0, border_policy="constant")
        with self.assertRaisesRegex(ValueError, "configured pixel limit"):
            self.execute("resize", target_width=1000, target_height=1000)
        self.assertFalse((self.root / "resize.png").exists())

    def test_cli_reuses_saved_selection_and_rebuilds_missing_output(self):
        output = self.root / "candidates.jsonl"
        selection_path = output.with_suffix(".selection-I1.jsonl")
        code_log = selection_path.with_suffix(".code.jsonl")
        generation = {"status": "accepted", "image_id": "frame"}
        selection = {"status": "selected", "image_id": "frame", "selected_mr": selected_mr("horizontal_flip"),
                     "candidate_pool_sha256": main.pool_digest(generation)}
        output.write_text(json.dumps(generation) + "\n")
        selection_path.write_text(json.dumps(selection) + "\n")
        argv = ["main.py", "--select", "--execute-code", "--iteration", "1", "--output", str(output)]

        with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images", return_value=[self.image]),
              patch.object(main.OllamaStages, "check_models_available") as ollama, patch("builtins.print")):
            self.assertEqual(main.main(), 0)
            self.assertEqual(main.main(), 0)
            records = code_log.read_text().splitlines()
            self.assertEqual(len(records), 1)
            Path(json.loads(records[0])["label_path"]).unlink()
            self.assertEqual(main.main(), 0)
            self.assertEqual(len(code_log.read_text().splitlines()), 2)
            self.image.instances[0]["class_id"] = 4
            self.assertEqual(main.main(), 0)
            records = [json.loads(line) for line in code_log.read_text().splitlines()]
            self.assertEqual(len(records), 3)
            self.assertNotEqual(records[0]["label_path"], records[-1]["label_path"])
        ollama.assert_not_called()
        self.assertEqual(len(selection_path.read_text().splitlines()), 1)
