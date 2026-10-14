import numpy as np
import pytest

from amt.core.executor import execute_mr, greedy_match, iou_matrix
from amt.core.schemas import Detection
from amt.core.transforms import apply_transform, is_supported
from amt.knowledge.loaders import load_mr_knowledge_base

H, W = 120, 200
BOX = (40, 30, 80, 70)


def scene() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    x1, y1, x2, y2 = BOX
    img[y1:y2, x1:x2] = 255
    return img


def bright_blob(box_cls=4, thr=200):
    # threshold above the gray border fill (114) used by geometric transforms
    class Det:
        def predict(self, image):
            ys, xs = np.where(image.max(axis=2) > thr)
            if len(xs) == 0:
                return []
            return [Detection(box=(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), cls=box_cls)]

    return Det()


class ConstantDetector:
    """Ignores the image, so it can't follow any transformation."""

    def predict(self, image):
        return [Detection(box=BOX, cls=4)]


def mr(mr_id):
    return next(m for m in load_mr_knowledge_base() if m.mr_id == mr_id)


def box_arr():
    return np.array([BOX], dtype=float)


@pytest.mark.parametrize(
    "ttype,params",
    [
        ("flip_horizontal", {}),
        ("flip_vertical", {}),
        ("rotate", {"angle": 20}),
        ("rotate", {"angle": -30}),
        ("shear", {"degrees": 15}),
        ("scale_and_pad", {"scale": 0.6}),
    ],
)
def test_box_map_follows_the_pixels(ttype, params):
    out = apply_transform(ttype, scene(), params)
    ys, xs = np.where(out.image.max(axis=2) > 200)
    actual = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=float)
    mapped = out.box_map(box_arr())
    assert iou_matrix(mapped, actual)[0, 0] > 0.85


def test_unknown_and_missing_params():
    assert is_supported("rotate") and not is_supported("warp_speed")
    with pytest.raises(ValueError):
        apply_transform("warp_speed", scene(), {})
    with pytest.raises(ValueError):
        apply_transform("rotate", scene(), {})


def test_greedy_match_is_one_to_one_and_class_aware():
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10]], float)
    assert len(greedy_match(a, np.array([1, 1]), b, np.array([1]), 0.5, True)) == 1
    assert greedy_match(a, np.array([1, 1]), b, np.array([2]), 0.5, True) == []


def test_flip_mr_passes_for_equivariant_detector():
    r = execute_mr(mr("MR-PRE-003"), scene(), bright_blob(), "img")
    assert r.applicable and not r.violation and r.metric_value == pytest.approx(1.0)


def test_flip_mr_violated_by_detector_that_ignores_the_image():
    r = execute_mr(mr("MR-PRE-003"), scene(), ConstantDetector(), "img")
    assert r.applicable and r.violation and r.metric_value == 0.0


def test_brightness_mr_violation_depends_on_parameter():
    m = mr("MR-PRE-006")
    # detector thresholds at 150: factor 0.7 keeps the blob at 178, factor 0.5 dims it to 127
    det = bright_blob(thr=150)
    assert not execute_mr(m, scene(), det, "img", {"factor": 0.7}).violation
    r = execute_mr(m, scene(), det, "img", {"factor": 0.5})
    assert r.applicable and r.violation and r.metric_value == 0.0


def test_scale_mr_uses_recall_and_restricts_classes():
    m = mr("MR-PRE-007")
    r = execute_mr(m, scene(), bright_blob(), "img", {"scale": 0.7})
    assert r.metric_name == "recall_of_source" and not r.violation
    m2 = m.model_copy(deep=True)
    m2.relation.compare.restrict_to_classes = [9]
    r2 = execute_mr(m2, scene(), bright_blob(), "img", {"scale": 0.7})
    assert not r2.applicable and not r2.violation


def test_param_outside_param_space_rejected():
    with pytest.raises(ValueError):
        execute_mr(mr("MR-PRE-007"), scene(), bright_blob(), "img", {"scale": 0.33})


def test_boxes_pushed_out_of_frame_are_ignored():
    # a rotation of 30 deg moves a corner object off the image; it must not count as a missed detection
    img = np.zeros((H, W, 3), np.uint8)
    img[0:20, 0:20] = 255
    r = execute_mr(mr("MR-PRE-005"), img, bright_blob(), "img", {"angle": 30})
    assert not r.violation and not r.applicable


@pytest.mark.slow
def test_all_seed_mrs_run_end_to_end_with_real_yolo():
    from pathlib import Path

    from amt.core.config import load_config
    from amt.core.detector import YoloDetector
    from amt.core.visdrone import VisDroneDataset

    cfg = load_config()
    if not (Path(cfg["paths"]["yolo_weights"]).is_file() and Path(cfg["paths"]["dataset_root"]).is_dir()):
        pytest.skip("assets not present")
    det = YoloDetector.from_config(cfg)
    ds = VisDroneDataset(cfg["paths"]["dataset_root"])
    img = ds.load_image(ds[0])
    for m in load_mr_knowledge_base():
        r = execute_mr(m, img, det, ds[0].image_id)
        assert r.applicable, m.mr_id
        assert 0.0 <= r.metric_value <= 1.0
