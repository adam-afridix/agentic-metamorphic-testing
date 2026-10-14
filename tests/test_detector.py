from pathlib import Path

import pytest

from amt.core.config import load_config
from amt.core.detector import YoloDetector
from amt.core.visdrone import VisDroneDataset

cfg = load_config()
pytestmark = pytest.mark.slow


def _need_assets():
    if not Path(cfg["paths"]["yolo_weights"]).is_file():
        pytest.skip("yolov8n.pt not present")
    if not Path(cfg["paths"]["dataset_root"]).is_dir():
        pytest.skip("VisDrone folder not present")


def test_yolo_returns_visdrone_class_ids_on_real_image():
    _need_assets()
    det = YoloDetector.from_config(cfg)
    ds = VisDroneDataset(cfg["paths"]["dataset_root"])
    dets = det.predict(ds.load_image(ds[0]))
    assert len(dets) > 0
    allowed = set(cfg["detector"]["coco_to_visdrone"].values())
    assert all(d.cls in allowed for d in dets)
    h, w = ds.load_image(ds[0]).shape[:2]
    assert all(0 <= d.box[0] < d.box[2] <= w + 1 and 0 <= d.box[1] < d.box[3] <= h + 1 for d in dets)


def test_unmapped_coco_classes_are_dropped():
    _need_assets()
    det = YoloDetector(cfg["paths"]["yolo_weights"], {}, device="cpu")
    ds = VisDroneDataset(cfg["paths"]["dataset_root"])
    assert det.predict(ds.load_image(ds[0])) == []
