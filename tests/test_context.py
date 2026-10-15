from pathlib import Path

import numpy as np
import pytest

from amt.bandit.context import (
    FEATURE_NAMES,
    ContextExtractor,
    ContextFeatures,
    context_from_annotations,
    context_from_detections,
)
from amt.core.schemas import Detection, GroundTruthBox

IMG = np.full((640, 640, 3), 128, np.uint8)  # scale to the detector input is 1.0


def det(x1, y1, x2, y2, cls=4):
    return Detection(box=(x1, y1, x2, y2), cls=cls)


def test_no_detections_gives_zero_object_features_but_real_brightness():
    ctx = context_from_detections(IMG, [])
    assert ctx.n_objects == 0 and ctx.has_large_vehicles == 0.0
    assert (ctx.small_object_frac, ctx.large_object_frac, ctx.border_density) == (0.0, 0.0, 0.0)
    assert ctx.brightness == pytest.approx(128 / 255, abs=0.01)


def test_brightness_separates_dark_and_bright_images():
    dark = context_from_detections(np.full((100, 100, 3), 20, np.uint8), [])
    bright = context_from_detections(np.full((100, 100, 3), 230, np.uint8), [])
    assert dark.is_dark and dark.brightness < 0.1
    assert not bright.is_dark and bright.brightness > 0.85


def test_large_vehicle_presence_uses_the_class_group():
    assert context_from_detections(IMG, [det(10, 10, 50, 50, cls=6)]).has_large_vehicles == 1.0  # truck
    assert context_from_detections(IMG, [det(10, 10, 50, 50, cls=9)]).has_large_vehicles == 1.0  # bus
    assert context_from_detections(IMG, [det(10, 10, 50, 50, cls=4)]).has_large_vehicles == 0.0  # car


def test_size_distribution_bins_follow_input_resolution():
    dets = [det(100, 100, 120, 120), det(200, 200, 215, 215), det(300, 300, 350, 350), det(400, 100, 540, 240)]
    ctx = context_from_detections(IMG, dets)  # sizes 20, 15, 50, 140 px
    assert ctx.small_object_frac == 0.5 and ctx.medium_object_frac == 0.25 and ctx.large_object_frac == 0.25
    assert ctx.small_object_frac + ctx.medium_object_frac + ctx.large_object_frac == pytest.approx(1.0)


def test_size_is_measured_at_detector_resolution_not_raw_pixels():
    big = np.full((1280, 1280, 3), 128, np.uint8)  # 2x larger image: a 50 px object counts as 25 px
    assert context_from_detections(big, [det(100, 100, 150, 150)]).small_object_frac == 1.0
    assert context_from_detections(IMG, [det(100, 100, 150, 150)]).small_object_frac == 0.0


def test_border_density_counts_boxes_near_the_edge():
    dets = [det(0, 100, 40, 140), det(600, 300, 640, 340), det(300, 300, 340, 340), det(310, 5, 350, 45)]
    assert context_from_detections(IMG, dets).border_density == 0.75


def test_vector_has_the_documented_features_and_range():
    ctx = context_from_detections(IMG, [det(0, 0, 30, 30, cls=6), det(300, 300, 420, 420)])
    v = ctx.vector()
    assert v.shape == (len(FEATURE_NAMES),) and (v >= 0).all() and (v <= 1).all()
    assert v[0] == 1.0


def test_dict_round_trip_keeps_classes():
    ctx = context_from_detections(IMG, [det(10, 10, 50, 50, cls=6), det(80, 80, 120, 120, cls=4)])
    again = ContextFeatures.from_dict(ctx.to_dict())
    assert again == ctx and again.classes_present == frozenset({4, 6})


def test_description_mentions_the_salient_facts():
    dets = [det(i * 20, 200, i * 20 + 10, 210, cls=6 if i == 0 else 4) for i in range(31)]
    text = context_from_detections(np.full((640, 640, 3), 15, np.uint8), dets).describe()
    for phrase in ("large vehicles", "small objects", "dense", "low-light"):
        assert phrase in text


def test_bucket_label_combines_vehicles_and_lighting():
    assert context_from_detections(np.full((64, 64, 3), 10, np.uint8), [det(1, 1, 9, 9, cls=9)]).bucket() == "large-vehicles/dark"
    assert context_from_detections(np.full((64, 64, 3), 240, np.uint8), []).bucket() == "no-large-vehicles/bright"


def test_annotation_context_drops_ignored_and_other_classes():
    gts = [
        GroundTruthBox(box=(10, 10, 50, 50), cls=6),
        GroundTruthBox(box=(60, 60, 90, 90), cls=0),
        GroundTruthBox(box=(100, 100, 130, 130), cls=11),
    ]
    ctx = context_from_annotations(IMG, gts)
    assert ctx.n_objects == 1 and ctx.has_large_vehicles == 1.0


def test_extractor_runs_the_detector_once():
    class Stub:
        calls = 0

        def predict(self, image):
            self.calls += 1
            return [det(10, 10, 50, 50, cls=9)]

    stub = Stub()
    ctx = ContextExtractor(stub).extract(IMG)
    assert stub.calls == 1 and ctx.has_large_vehicles == 1.0


@pytest.mark.slow
def test_real_image_context_from_yolo_and_annotations():
    from amt.core.config import load_config
    from amt.core.detector import YoloDetector
    from amt.core.visdrone import VisDroneDataset

    cfg = load_config()
    if not Path(cfg["paths"]["dataset_root"]).is_dir():
        pytest.skip("VisDrone folder not present")
    sample = VisDroneDataset(cfg["paths"]["dataset_root"])[0]
    img = VisDroneDataset.load_image(sample)
    pred = ContextExtractor(YoloDetector.from_config(cfg)).extract(img)
    gt = context_from_annotations(img, VisDroneDataset.load_annotations(sample))
    assert 0 <= pred.brightness <= 1 and pred.brightness == pytest.approx(gt.brightness)
    assert gt.n_objects > 0
