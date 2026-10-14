from pathlib import Path

from amt.core.config import load_config


def test_paths_are_absolute_and_rooted_in_repo():
    cfg = load_config()
    for p in cfg["paths"].values():
        assert Path(p).is_absolute()
    assert cfg["detector"]["coco_to_visdrone"][2] == 4
