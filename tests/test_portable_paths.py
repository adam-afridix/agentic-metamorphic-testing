"""Verify that cached artifact paths can follow a moved project directory."""

import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import main
from amt.mr_generation.visdrone_test_loader import TestImage


class PortablePathTests(TestCase):
    def test_records_have_project_relative_paths_and_resolve_older_paths(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "REPOfyp"
            image = root / "outputs" / "example.png"
            image.parent.mkdir(parents=True)
            image.touch()
            external = Path(temporary) / "external.png"
            external.touch()
            with patch.object(main, "PROJECT_ROOT", root):
                output = StringIO()
                main.write_record(output, {"image_path": str(image), "source_path": str(external)})
                record = json.loads(output.getvalue())
                self.assertEqual(record["image_path"], "outputs/example.png")
                self.assertEqual(record["source_path"], str(external))
                for saved in (record["image_path"], r"Z:\FYP\REPOfyp\outputs\example.png",
                              "/mnt/z/FYP/REPOfyp/outputs/example.png"):
                    with self.subTest(saved=saved):
                        self.assertEqual(main.saved_artifact_path(saved), image)

    def test_mask_digest_matches_across_drives_for_same_image_and_labels(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "source.jpg"
            second = root / "moved.jpg"
            first.write_bytes(b"same pixels")
            second.write_bytes(first.read_bytes())
            mr = {"mr_id": "MR-source-I1"}
            before = TestImage("source", first, 1, 1, [])
            after = TestImage("source", second, 1, 1, [])
            self.assertEqual(main.mask_input_digest(before, mr, {}), main.mask_input_digest(after, mr, {}))
