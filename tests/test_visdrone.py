from pathlib import Path

import cv2
import numpy as np
import pytest

from amt.core.config import load_config
from amt.core.visdrone import VisDroneDataset, parse_annotation_file


def _make_root(tmp_path: Path) -> Path:
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.jpg"), np.zeros((20, 30, 3), np.uint8))
    (tmp_path / "annotations" / "a.txt").write_text(
        "10,5,4,6,1,4,0,0\n0,0,8,8,0,0,0,0\n3,3,2,2,1,1,1,2\n", encoding="utf-8"
    )
    return tmp_path


def test_parse_converts_xywh_to_xyxy_and_drops_ignored(tmp_path):
    root = _make_root(tmp_path)
    boxes = parse_annotation_file(root / "annotations" / "a.txt")
    assert [b.cls for b in boxes] == [4, 1]
    assert boxes[0].box == (10, 5, 14, 11)
    assert boxes[1].occlusion == 2


def test_parse_keep_ignored(tmp_path):
    root = _make_root(tmp_path)
    assert len(parse_annotation_file(root / "annotations" / "a.txt", keep_ignored=True)) == 3


def test_parse_rejects_malformed_line(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_annotation_file(p)


def test_dataset_pairs_and_loads(tmp_path):
    ds = VisDroneDataset(_make_root(tmp_path))
    assert len(ds) == 1 and ds.ids() == ["a"]
    assert ds.load_image(ds[0]).shape == (20, 30, 3)


def test_dataset_detects_unpaired_files(tmp_path):
    root = _make_root(tmp_path)
    (root / "annotations" / "extra.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        VisDroneDataset(root)


@pytest.mark.slow
def test_real_test_dev_folder():
    root = load_config()["paths"]["dataset_root"]
    if not Path(root).is_dir():
        pytest.skip("VisDrone folder not present")
    ds = VisDroneDataset(root)
    assert len(ds) == 1610
    assert len(ds.load_annotations(ds[0])) > 0
