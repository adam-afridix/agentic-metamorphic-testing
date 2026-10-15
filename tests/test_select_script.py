import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("run_select", ROOT / "scripts" / "run_select.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_unknown_mode_is_rejected_before_any_work():
    with pytest.raises(SystemExit):
        load_script().main(["--modes", "bandit,greedy"])


@pytest.mark.slow
def test_end_to_end_run_writes_steps_state_and_summary(tmp_path):
    from amt.core.config import load_config

    if not Path(load_config()["paths"]["dataset_root"]).is_dir():
        pytest.skip("VisDrone folder not present")
    rc = load_script().main(["--steps", "40", "--n-images", "6", "--modes", "bandit,random", "--window", "10", "--out", str(tmp_path)])
    assert rc == 0
    for mode in ("bandit", "random"):
        run = tmp_path / mode
        steps = [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(steps) == 40 and all(s["mode"] == mode and s["seed"] == 0 for s in steps)
        assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["steps"] == 40
        assert json.loads((run / "run.json").read_text(encoding="utf-8"))["reward"] == "simulated"
    assert (tmp_path / "bandit" / "state.json").exists()
    # resuming continues the numbering instead of starting over
    load_script().main(["--steps", "10", "--n-images", "6", "--modes", "bandit", "--resume", "--window", "10", "--out", str(tmp_path)])
    resumed = [json.loads(line) for line in (tmp_path / "bandit" / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [s["step"] for s in resumed] == list(range(50))
