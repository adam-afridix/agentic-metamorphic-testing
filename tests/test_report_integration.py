import importlib.util
import json
from pathlib import Path

import numpy as np

from amt.bandit.context import ContextFeatures
from amt.bandit.reward import SimulatedRewardProvider
from amt.core.schemas import ExecutionResult
from amt.generation.pipeline import run_pipeline
from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge
from amt.reporting import LoggedLLM, RunSession
from amt.reporting import helpers as rh
from amt.reporting.observers import generation_observer
from amt.selection.loop import SelectionLoop
from amt.selection.selector import Selection

KB = load_mr_knowledge_base()
ROOT = Path(__file__).resolve().parents[1]
CTX = ContextFeatures(1.0, 0.7, 0.3, 0.0, 0.2, 0.3, 20, frozenset({4, 6}))


def scale_mr(name, values):
    return {
        "name": name, "description": "d",
        "transform": {"type": "scale_and_pad", "params": {"scale": values[0]}, "param_space": {"scale": values}, "affects_boxes": True},
        "relation": {"type": "subset_preserving", "box_mapping": "scale_about_center",
                     "compare": {"restrict_to_classes": [6, 9], "min_recall_of_source": 0.8}},
        "applicability": {"image_conditions": [], "target_classes": [6, 9]}, "visdrone_rationale": "r", "tags": ["scale"],
    }


class Scripted:
    model = "stub"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, json_mode=False, temperature=None, seed=None):
        return json.dumps(self.replies.pop(0))


def test_loop_observer_fires_in_pipeline_order_and_execution_sits_between_params_and_reward():
    seen = []
    loop = SelectionLoop(
        KB, SimulatedRewardProvider(), observer=lambda event, **d: seen.append(event),
        execute=lambda mr, params, image_id: (seen.append("EXECUTE"), ExecutionResult(
            mr_id=mr.mr_id, params=params, image_id=image_id, applicable=True, violation=False, metric_name="f1_agreement",
            metric_value=0.9, n_source=2, n_followup=2))[1],
    )
    loop.step(0, "img", CTX)
    assert seen == ["step_start", "eligibility", "scores", "selection", "params", "EXECUTE", "step_end"]


def test_hybrid_scores_are_reported_before_the_selector_decides():
    order = []

    class Pick:
        def select(self, ctx, eligible, scores, seed=None):
            order.append("SELECTOR")
            return Selection(eligible[0].mr_id, "llm", "r", [m.mr_id for m in eligible])

    loop = SelectionLoop(KB, SimulatedRewardProvider(), mode="hybrid", selector=Pick(), observer=lambda event, **d: order.append(event))
    loop.step(0, "img", CTX)
    assert order.index("scores") < order.index("SELECTOR") < order.index("selection")


def test_random_mode_reports_no_scores_and_no_policy():
    seen = {}
    loop = SelectionLoop(KB, SimulatedRewardProvider(), mode="random", observer=lambda event, **d: seen.setdefault(event, d))
    loop.step(0, "img", CTX)
    assert "scores" not in seen and seen["params"]["policy"] is None and seen["selection"]["selection"] is None


def test_observer_is_optional_and_does_not_change_results():
    plain = SelectionLoop(KB, SimulatedRewardProvider(seed=1), seed=1)
    watched = SelectionLoop(KB, SimulatedRewardProvider(seed=1), seed=1, observer=lambda *a, **k: None)
    ctxs = {"a": CTX}
    assert [r["mr_id"] for r in plain.run(30, ["a"], ctxs)] == [r["mr_id"] for r in watched.run(30, ["a"], ctxs)]


def test_generation_observer_writes_candidates_repairs_and_outcomes_in_order(tmp_path):
    good = scale_mr("big_vehicle_scale", [0.6, 0.7, 0.8])
    broken = {**scale_mr("too_big", [0.7, 1.4]), "transform": {**scale_mr("x", [0.7])["transform"], "type": "warp_speed"}}
    fixed = scale_mr("too_big", [0.6, 0.7])
    client_replies = [{"mrs": [good, broken]}, fixed]
    with RunSession(tmp_path, "gen") as run:
        llm = LoggedLLM(Scripted(client_replies), run)
        run_pipeline(llm, load_visdrone_knowledge(), KB, n_total=2, per_call=2, observer=generation_observer(run))
    titles = [e.title for e in run.log.events if e.kind == "event"]
    joined = " | ".join(titles)
    assert titles.index("Asking Qwen for 2 new MRs") < titles.index("Qwen proposed 2 candidate MRs")
    assert "Checking “big_vehicle_scale”: passes first time" in titles
    assert any(t.startswith("Checking “too_big”") and "problem(s) found" in t for t in titles)
    assert any("Qwen call #2: Qwen repairs" in t for t in titles) and "accepted after 1 repair(s)" in joined
    assert titles.index("Checking “too_big”: 1 problem(s) found") < titles.index("Qwen call #2: Qwen repairs an MR that failed validation")
    assert (tmp_path / "report.html").exists()


def test_rejected_mr_is_a_warning_not_an_error(tmp_path):
    broken = {**scale_mr("hopeless", [0.7]), "transform": {**scale_mr("x", [0.7])["transform"], "type": "warp_speed"}}
    with RunSession(tmp_path, "gen") as run:
        run_pipeline(LoggedLLM(Scripted([{"mrs": [broken]}, broken]), run), load_visdrone_knowledge(), KB, n_total=1, per_call=1,
                     observer=generation_observer(run))
    rejected = next(e for e in run.log.events if "rejected" in e.title)
    assert rejected.level == "warning" and run.status == "finished with warnings"


def test_run_cluster_script_writes_an_html_report_next_to_its_data(tmp_path):
    spec = importlib.util.spec_from_file_location("run_cluster", ROOT / "scripts" / "run_cluster.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--out", str(tmp_path)]) == 0
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "MR clustering run" in page and "groups found" in page and "gaussian_blur_invariance" in page
    assert (tmp_path / "events.jsonl").exists() and (tmp_path / "report.json").exists()


def test_helpers_build_tables_from_real_objects():
    table = rh.eligibility_table(KB, CTX)
    assert len(table.rows) == len(KB) and all(str(r[2]) == "allowed" for r in table.rows)
    dark_only = KB[0].model_copy(update={"applicability": KB[0].applicability.model_copy(update={"image_conditions": ["night"]})})
    assert str(rh.eligibility_table([dark_only], CTX).rows[0][2]) == "not allowed"
    ctx = rh.context_facts(CTX)
    assert ctx["Objects found"] == 20 and "Context group" in ctx
    runs = {m: [{"step": i, "reward": 0.5, "regret": 0.1, "mr_id": "a", "best_mr_id": "a"} for i in range(40)] for m in ("bandit", "random")}
    charts = rh.curves(runs)
    assert len(charts) == 4 and {s.name for s in charts[0].series} == {rh.MODE_NAME["bandit"], rh.MODE_NAME["random"]}
    slots = {s.name: s.slot for s in charts[0].series}
    assert slots[rh.MODE_NAME["bandit"]] == 0 and slots[rh.MODE_NAME["random"]] == 1  # colour follows the policy, not its rank
    gallery = rh.transform_gallery(KB[:2], np.full((60, 80, 3), 120, np.uint8))
    assert len(gallery) == 2 and gallery[0].uri.startswith("data:image/jpeg")
