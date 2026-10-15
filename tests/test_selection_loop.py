import json

import numpy as np
import pytest

from amt.bandit.context import ContextFeatures
from amt.bandit.reward import SimulatedRewardProvider
from amt.core.schemas import ExecutionResult
from amt.knowledge.loaders import load_mr_knowledge_base
from amt.selection import metrics
from amt.selection.loop import NoEligibleMR, SelectionLoop
from amt.selection.pool import load_pool
from amt.selection.store import RunStore

KB = load_mr_knowledge_base()


def make_contexts(n=12):
    """A spread of contexts: with/without large vehicles, small/large objects, border-heavy, dark/bright."""
    rng = np.random.default_rng(5)
    contexts = {}
    for i in range(n):
        small = float(rng.uniform(0.1, 0.95))
        contexts[f"img{i}"] = ContextFeatures(
            float(i % 2), small, 1 - small, 0.0, float(rng.uniform(0, 0.5)), float(rng.uniform(0.08, 0.6)),
            int(rng.integers(3, 60)), frozenset({4, 6} if i % 2 else {4}),
        )
    return contexts


CONTEXTS = make_contexts()
IDS = sorted(CONTEXTS)


def run(mode="bandit", steps=600, seed=0, **kw):
    loop = SelectionLoop(KB, SimulatedRewardProvider(seed=seed), mode=mode, seed=seed, **kw)
    return loop, loop.run(steps, IDS, CONTEXTS)


def test_record_contains_everything_that_must_be_persisted():
    _, recs = run(steps=5)
    r = recs[0]
    for key in ("step", "image_id", "mode", "seed", "bucket", "context", "eligible", "mr_id", "params",
                "score", "reward", "execution", "expected", "best_mr_id", "regret"):
        assert key in r
    assert r["seed"] == 0 and r["mr_id"] in r["eligible"] and 0 <= r["reward"] <= 1 and r["regret"] >= -1e-9
    json.dumps(r)  # must be serialisable as-is


def test_bandit_learns_and_beats_random():
    for seed in (0, 1, 2):
        _, learned = run("bandit", steps=900, seed=seed)
        _, baseline = run("random", steps=900, seed=seed)
        late = lambda recs: np.mean([r["regret"] for r in recs[-300:]])  # noqa: E731
        assert late(learned) < 0.6 * late(baseline)
        assert late(learned) < np.mean([r["regret"] for r in learned[:100]])
        assert metrics.cumulative_regret(learned)[-1] < metrics.cumulative_regret(baseline)[-1]


def test_random_mode_never_learns():
    loop, recs = run("random", steps=50)
    assert loop.bandit.arms == {} and loop.params.stats == {}
    assert all(r["score"] is None and r["selection"] is None for r in recs)


def test_same_seed_reproduces_the_run():
    assert [(r["image_id"], r["mr_id"], r["params"], r["reward"]) for r in run(seed=3, steps=80)[1]] == [
        (r["image_id"], r["mr_id"], r["params"], r["reward"]) for r in run(seed=3, steps=80)[1]
    ]


def test_resuming_from_saved_state_matches_an_uninterrupted_run(tmp_path):
    _, whole = run(steps=120, seed=4)
    first = SelectionLoop(KB, SimulatedRewardProvider(seed=4), seed=4)
    store = RunStore(tmp_path)
    first.run(60, IDS, CONTEXTS, store=store)
    bandit, params = store.load_state()
    second = SelectionLoop(KB, SimulatedRewardProvider(seed=4), seed=4, bandit=bandit, param_policy=params)
    rest = second.run(60, IDS, CONTEXTS, start_step=60)
    assert [(r["mr_id"], r["params"]) for r in rest] == [(r["mr_id"], r["params"]) for r in whole[60:]]


def test_execution_hook_result_is_stored_and_passed_to_the_reward():
    seen = []

    def execute(mr, params, image_id):
        seen.append((mr.mr_id, image_id))
        return ExecutionResult(mr_id=mr.mr_id, params=params, image_id=image_id, applicable=True, violation=True,
                               metric_name="f1_agreement", metric_value=0.4, n_source=3, n_followup=2)

    _, recs = run(steps=6, execute=execute)
    assert len(seen) == 6 and recs[0]["execution"]["violation"] is True and recs[0]["execution"]["metric_value"] == 0.4


def test_hybrid_uses_the_selector_and_records_its_decision():
    class Pick:
        def select(self, ctx, eligible, scores, seed=None):
            from amt.selection.selector import Selection

            return Selection("MR-PRE-007", "llm", "because", [m.mr_id for m in eligible])

    loop, recs = run("hybrid", steps=10, selector=Pick())
    assert {r["mr_id"] for r in recs} == {"MR-PRE-007"} and recs[0]["selection"]["reason"] == "because"
    assert loop.bandit.arms["MR-PRE-007"].pulls == 10  # the chosen arm still learns


def test_hybrid_without_selector_and_unknown_mode_are_errors():
    with pytest.raises(ValueError):
        SelectionLoop(KB, SimulatedRewardProvider(), mode="hybrid")
    with pytest.raises(ValueError):
        SelectionLoop(KB, SimulatedRewardProvider(), mode="greedy")


def test_steps_without_an_eligible_mr_are_skipped():
    candidates = [m.model_copy(update={"status": "candidate"}) for m in KB]
    loop = SelectionLoop(candidates, SimulatedRewardProvider())
    with pytest.raises(NoEligibleMR):
        loop.step(0, "img0", CONTEXTS["img0"])
    assert loop.run(5, IDS, CONTEXTS) == []


def test_images_are_chosen_by_seed_and_step_only():
    loop = SelectionLoop(KB, SimulatedRewardProvider(), seed=9)
    assert [loop.pick_image(t, IDS) for t in range(20)] == [SelectionLoop(KB, SimulatedRewardProvider(), seed=9).pick_image(t, IDS) for t in range(20)]


# ---- store ----

def test_store_round_trips_steps_and_policy_state(tmp_path):
    loop, recs = run(steps=30)
    store = RunStore(tmp_path / "run")
    for r in recs:
        store.append_step(r)
    store.save_state(loop.bandit, loop.params)
    assert store.read_steps() == json.loads(json.dumps(recs))
    bandit, params = store.load_state()
    assert {k: a.pulls for k, a in bandit.arms.items()} == {k: a.pulls for k, a in loop.bandit.arms.items()}
    assert params.stats == loop.params.stats


def test_store_reset_and_missing_state(tmp_path):
    store = RunStore(tmp_path)
    assert store.read_steps() == [] and store.load_state() is None
    store.append_step({"step": 0})
    store.reset()
    assert store.read_steps() == []


# ---- metrics ----

def steps_with_regret(values):
    return [{"step": i, "reward": 0.5, "regret": v, "mr_id": "a", "best_mr_id": "a", "bucket": "x"} for i, v in enumerate(values)]


def test_cumulative_series_and_missing_oracle():
    s = steps_with_regret([0.5, 0.25, 0.0])
    assert metrics.cumulative_regret(s).tolist() == [0.5, 0.75, 0.75]
    assert metrics.cumulative_reward(s).tolist() == [0.5, 1.0, 1.5]
    with pytest.raises(ValueError):
        metrics.cumulative_regret([{"reward": 1.0}])


def test_convergence_step_is_where_regret_settles_for_good():
    s = steps_with_regret([0.5] * 100 + [0.0] * 100)
    assert metrics.convergence_step(s, window=20, tolerance=0.05) == 117  # a window may hold 2 of the 0.5s (average 0.05); the first one ends at step 117
    assert metrics.convergence_step(steps_with_regret([0.5] * 100), window=20) is None
    assert metrics.convergence_step(steps_with_regret([0.0] * 10), window=20) is None  # too short to tell
    relapse = steps_with_regret([0.0] * 60 + [0.5] * 20 + [0.0] * 60)
    assert metrics.convergence_step(relapse, window=20, tolerance=0.05) == 97  # not at the early lull: the last window above tolerance starts at 77


def test_selection_frequency_is_per_context_bucket():
    s = [{"bucket": "A", "mr_id": "x"}, {"bucket": "A", "mr_id": "x"}, {"bucket": "A", "mr_id": "y"}, {"bucket": "B", "mr_id": "y"}]
    assert metrics.selection_frequency_by_context(s) == {"A": {"x": 2 / 3, "y": 1 / 3}, "B": {"y": 1.0}}


def test_optimal_choice_rate_and_summary_on_a_real_run():
    _, recs = run(steps=300)
    summary = metrics.summarize(recs)
    assert summary["steps"] == 300 and summary["total_regret"] >= 0
    assert 0 <= summary["optimal_choice_rate_last_window"] <= 1
    assert sum(summary["selection_frequency_by_context"][next(iter(summary["selection_frequency_by_context"]))].values()) == pytest.approx(1)
    json.dumps(summary)


# ---- pool ----

def mr_dict(mr_id, name, factor, status="validated"):
    return {
        "mr_id": mr_id, "name": name, "source": "llm_generated", "status": status, "description": "d",
        "transform": {"type": "brightness", "params": {"factor": factor}, "param_space": {"factor": [0.6, factor]}, "affects_boxes": False},
        "relation": {"type": "invariant", "box_mapping": "identity", "compare": {"min_f1_agreement": 0.8}},
        "visdrone_rationale": "r", "tags": ["night"],
    }


def test_pool_adds_generated_mrs_that_still_validate_and_reports_the_rest(tmp_path):
    path = tmp_path / "accepted.json"
    path.write_text(json.dumps([
        mr_dict("MR-GEN-0001", "dusk_gamma", 0.7),
        mr_dict("MR-GEN-0002", "identity_gamma", 1.0),  # factor 1.0 changes nothing: an older run may have accepted it
        mr_dict("MR-GEN-0003", "not_validated", 0.8, status="candidate"),
    ]), encoding="utf-8")
    pool, dropped = load_pool(KB, path)
    assert [m.mr_id for m in pool][-1] == "MR-GEN-0001" and len(pool) == len(KB) + 1
    assert {d["mr_id"] for d in dropped} == {"MR-GEN-0002", "MR-GEN-0003"}


def test_pool_without_generated_file_is_the_validated_predefined_mrs():
    pool, dropped = load_pool(KB)
    assert len(pool) == len(KB) and dropped == []
