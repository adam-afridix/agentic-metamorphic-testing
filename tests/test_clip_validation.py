"""Exercise ordered CLIP scoring and saved-edit routing without weights."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import yaml
from PIL import Image

import main
from amt.mr_generation.clip_validation import ClipVerifier, similarity_matrix
from amt.mr_generation.visdrone_test_loader import TestImage


class ClipValidationTests(TestCase):
    def test_similarity_matrix_uses_all_features(self):
        images = np.array([[2, 0, 0], [0, 3, 4]], dtype=float)
        descriptions = np.array([[3, 0, 0], [0, 0, 4]], dtype=float)
        np.testing.assert_allclose(similarity_matrix(images, descriptions), [[1, 0], [0, 0.8]])

    def test_masked_pair_scores_and_thresholds(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, follow_up, mask = (root / f"{name}.png" for name in ("source", "edit", "mask"))
            Image.new("RGB", (30, 20), (10, 20, 30)).save(source)
            Image.new("RGB", (30, 20), (50, 60, 70)).save(follow_up)
            pixels = Image.new("L", (30, 20))
            pixels.paste(255, (0, 4, 6, 9))
            pixels.save(mask)
            settings = {"checkpoint_dir": "clip", "mask_context_px": 2, "min_after_gain": None,
                        "min_margin_gain": None}
            mr = {"parameters": {"clip_before": "an empty road", "clip_after": "a car on a road"}}
            scores = np.array([[0.31, 0.18], [0.20, 0.34]])
            verifier = ClipVerifier(settings, root)
            with patch.object(verifier, "infer", return_value=(scores, 512)) as infer:
                result = verifier.assess(source, follow_up, mr, mask)
                self.assertEqual(result["status"], "needs_review")
                self.assertEqual(result["cosine_similarity"], scores.tolist())
                self.assertEqual(result["embedding_dimensions"], 512)
                self.assertEqual(result["crop_xyxy"], [0, 2, 8, 11])
                self.assertAlmostEqual(result["after_similarity_gain"], 0.16)
                self.assertAlmostEqual(result["after_vs_before_margin_gain"], 0.27)
                images, descriptions = infer.call_args.args
                self.assertEqual([image.size for image in images], [(8, 9), (8, 9)])
                self.assertEqual(descriptions, ["an empty road", "a car on a road"])
                settings.update(min_after_gain=0.1, min_margin_gain=0.2)
                self.assertEqual(verifier.assess(source, follow_up, mr, mask)["status"], "pass")
                settings["min_margin_gain"] = 0.3
                self.assertEqual(verifier.assess(source, follow_up, mr, mask)["status"], "needs_review")

    def test_saved_instruct_edit_routes_and_caches_without_ollama(self):
        settings = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))["mr_generation"]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, follow_up = (root / f"{name}.png" for name in ("source", "edit"))
            Image.new("RGB", (20, 10)).save(source)
            Image.new("RGB", (20, 10), "white").save(follow_up)
            frame = TestImage("frame", source, 20, 10, [])
            output = root / "candidates.jsonl"
            selection = output.with_suffix(".selection-I1.jsonl")
            mr = {"mr_id": "MR-source-I1", "type": "instruct_edit",
                  "parameters": {"clip_before": "a dark road", "clip_after": "a light road"}}
            selection.write_text(json.dumps({"status": "selected", "image_id": frame.image_id, "selected_mr": mr}) + "\n")
            edit_digest = main.image_edit_input_digest(frame, mr, settings["instruct"])
            edit = {"status": "edited", "image_id": frame.image_id, "mr_id": mr["mr_id"],
                    "image_path": str(follow_up), "input_sha256": edit_digest}
            selection.with_suffix(".instruct.jsonl").write_text(json.dumps(edit) + "\n")
            args = ["main.py", "--validate-clip", "--iteration", "1", "--output", str(output)]
            with (patch.object(sys, "argv", args), patch.object(main, "iter_test_images", return_value=[frame]),
                  patch.object(main, "OllamaStages") as ollama, patch("builtins.print"),
                  patch.object(ClipVerifier, "infer", return_value=(np.eye(2), 512)) as infer):
                self.assertEqual(main.main(), 0)
                self.assertEqual(main.main(), 0)
                infer.assert_called_once()
                ollama.assert_not_called()
            report = json.loads(selection.with_suffix(".clip-validation.jsonl").read_text())
            self.assertEqual(report["status"], "needs_review")
            self.assertEqual(report["cosine_similarity"], [[1, 0], [0, 1]])

    def test_legacy_edit_without_descriptions_needs_review_without_loading(self):
        verifier = ClipVerifier({"checkpoint_dir": "clip", "mask_context_px": 2, "min_after_gain": None,
                                 "min_margin_gain": None}, Path())
        with patch.object(verifier, "load") as load:
            self.assertEqual(verifier.assess(Path("source.png"), Path("follow-up.png"), {"parameters": {}},
                                              None)["status"], "needs_review")
        load.assert_not_called()
