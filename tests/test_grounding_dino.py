"""Check proposal coordinates and keep unapproved labels out of scoring."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

import main
from amt.mr_generation.grounding_dino import propose_flux_boxes
from amt.mr_generation.visdrone_test_loader import TestImage


SETTINGS = {"crop_padding_px": 10, "min_mask_coverage": 0.2, "box_threshold": 0.25, "text_threshold": 0.25}
MR = {"mr_id": "MR-frame-I1", "type": "flux_masked_edit",
      "parameters": {"operation": "insert", "class_name": "bus", "count": 1}}


class GroundingDinoTests(TestCase):
    def test_proposals_are_filtered_by_mask_and_mapped_to_full_image(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            follow_up, mask_path = root / "edit.png", root / "mask.png"
            Image.new("RGB", (100, 100)).save(follow_up)
            mask = Image.new("L", (100, 100))
            mask.paste(255, (40, 40, 50, 50))
            mask.paste(255, (55, 55, 60, 60))
            mask.save(mask_path)
            source = TestImage("frame", root / "frame.png", 100, 100, [])
            predictor = Mock()
            predictor.predict.return_value = [([10, 10, 20, 20], 0.8, "bus"),
                                              ([21, 21, 25, 25], 0.9, "bus"),
                                              ([0, 0, 5, 5], 0.99, "bus")]
            report = propose_flux_boxes(predictor, source, follow_up, mask_path, MR, SETTINGS)
            crop, query = predictor.predict.call_args.args
            self.assertEqual((crop.size, query), ((40, 40), "bus."))
            self.assertEqual(report["status"], "approved")
            self.assertEqual(report["expected_new_count"], 1)
            proposal, = report["proposals"]
            self.assertEqual(proposal["box_xywh_norm"], [0.45, 0.45, 0.1, 0.1])
            self.assertEqual(proposal["box_xyxy_pixels"], [40, 40, 50, 50])
            self.assertEqual(proposal["mask_coverage"], 1.0)
            predictor.predict.return_value = []
            empty = propose_flux_boxes(predictor, source, follow_up, mask_path, MR, SETTINGS)
            self.assertEqual((empty["status"], empty["proposals"]), ("approved", []))

    def test_cli_proposes_only_for_a_fresh_pass_and_preserves_existing_reviews(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection = root / "candidate.selection-I1.jsonl"
            (root / "model.safetensors").write_bytes(b"test checkpoint")
            config = {"grounding_dino": {**SETTINGS, "checkpoint": str(root)}, "flux": {"seed": 0}}
            frames, selections, gates, edits = [], [], [], []
            for key, status in (("passed", "pass"), ("failed", "fail"), ("stale", "pass")):
                mr = {**MR, "mr_id": f"MR-{key}-I1"}
                source, edited, mask = (root / f"{key}-{name}.png" for name in ("orig", "edit", "mask"))
                Image.new("RGB", (100, 100)).save(source)
                Image.new("RGB", (100, 100)).save(edited)
                Image.new("L", (100, 100), 255).save(mask)
                image = TestImage(key, source, 100, 100, [])
                digest = main.flux_input_digest(image, mr, mask, config["flux"])
                pair = main.detector_pair_digest(image, {}, digest, hashlib.sha256(edited.read_bytes()).hexdigest())
                if key == "stale":
                    Image.new("RGB", (100, 100), "white").save(edited)
                frames.append(image)
                base = {"image_id": key, "mr_id": mr["mr_id"], "iteration": 1}
                selections.append({**base, "status": "selected", "selected_mr": mr})
                gates.append({**base, "status": status, "detector_pair_sha256": pair})
                edits.append({**base, "status": "edited", "image_path": str(edited), "mask_path": str(mask),
                              "input_sha256": digest})
            for path, rows in ((selection, selections), (selection.with_suffix(".validation-summary.jsonl"), gates),
                               (selection.with_suffix(".flux.jsonl"), edits)):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            review_path = selection.with_suffix(".reviewed-follow-up.jsonl")
            review_path.write_text('{"status":"approved","image_id":"prior-review"}\n', encoding="utf-8")
            review_bytes = review_path.read_bytes()
            argv = ["main.py", "--propose-flux-boxes", "--iteration", "1", "--output", str(root / "candidate.jsonl")]
            with (patch.object(sys, "argv", argv), patch.object(main, "iter_test_images", return_value=frames),
                  patch("amt.mr_generation.grounding_dino.GroundingDino") as model, patch("builtins.print")):
                model.return_value.predict.return_value = [([10, 10, 20, 20], 0.8, "bus")]
                import yaml
                saved_config = yaml.safe_load((main.PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
                saved_config["mr_generation"].update(config)
                with patch.object(yaml, "safe_load", return_value=saved_config):
                    self.assertEqual(main.main(), 0)
                model.return_value.predict.assert_called_once()
            lines = selection.with_suffix(".flux-box-proposals.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual({row["image_id"]: row["status"] for row in map(json.loads, lines)},
                             {"passed": "approved", "stale": "stale_validation"})
            self.assertEqual(review_path.read_bytes(), review_bytes)
