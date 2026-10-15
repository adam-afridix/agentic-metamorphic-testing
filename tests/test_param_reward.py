import numpy as np
import pytest

from amt.bandit.context import ContextFeatures
from amt.bandit.param_policy import MAX_ARMS, ParamPolicy, param_combinations
from amt.bandit.reward import PROFILES, SimulatedRewardProvider
from amt.knowledge.loaders import load_mr_knowledge_base

KB = {m.mr_id: m for m in load_mr_knowledge_base()}
ROTATE, FLIP, SCALE, BRIGHT, BLUR = (KB[k] for k in ("MR-PRE-005", "MR-PRE-003", "MR-PRE-007", "MR-PRE-006", "MR-PRE-001"))


def ctx(large=0.0, small=0.5, border=0.1, brightness=0.33, n=10):
    return ContextFeatures(large, small, 1 - small, 0.0, border, brightness, n, frozenset({4}))


# ---- parameter policy ----

def test_combinations_follow_param_space():
    assert param_combinations(FLIP) == [{}]
    assert param_combinations(SCALE) == [{"scale": v} for v in (0.5, 0.6, 0.7, 0.8, 0.9)]


def test_multi_key_space_is_a_cartesian_product_and_too_big_is_rejected():
    two = ROTATE.model_copy(update={"transform": ROTATE.transform.model_copy(update={"param_space": {"angle": [5, 10], "extra": [1, 2, 3]}})})
    assert len(param_combinations(two)) == 6
    huge = ROTATE.model_copy(update={"transform": ROTATE.transform.model_copy(update={"param_space": {"a": list(range(MAX_ARMS + 1))}})})
    with pytest.raises(ValueError):
        param_combinations(huge)


def test_mr_without_parameters_returns_empty_choice_and_ignores_updates():
    policy = ParamPolicy()
    assert policy.choose(FLIP) == {}
    policy.update(FLIP, {}, 1.0)
    assert policy.stats == {}


def test_ucb1_tries_every_value_before_repeating():
    policy = ParamPolicy("ucb1", seed=0)
    seen = []
    for _ in range(5):
        p = policy.choose(SCALE)
        policy.update(SCALE, p, 0.5)
        seen.append(p["scale"])
    assert sorted(seen) == [0.5, 0.6, 0.7, 0.8, 0.9]


@pytest.mark.parametrize("kind", ["ucb1", "thompson"])
def test_policy_concentrates_on_the_best_value(kind):
    means = {0.5: 0.2, 0.6: 0.3, 0.7: 0.85, 0.8: 0.4, 0.9: 0.1}
    rng = np.random.default_rng(1)
    policy = ParamPolicy(kind, seed=1)
    picks = []
    for _ in range(600):
        p = policy.choose(SCALE)
        policy.update(SCALE, p, float(np.clip(means[p["scale"]] + rng.normal(0, 0.1), 0, 1)))
        picks.append(p["scale"])
    assert picks[-200:].count(0.7) > 140


def test_update_rejects_values_outside_param_space_and_clamps_rewards():
    policy = ParamPolicy("thompson")
    policy.choose(SCALE)
    with pytest.raises(ValueError):
        policy.update(SCALE, {"scale": 0.75}, 0.5)
    policy.update(SCALE, {"scale": 0.7}, 7.0)
    assert policy.mean_rewards("MR-PRE-007")['{"scale": 0.7}'] == 1.0


def test_unknown_policy_kind_is_an_error():
    with pytest.raises(ValueError):
        ParamPolicy("epsilon")


def test_policy_state_round_trip_continues_identically():
    a = ParamPolicy("thompson", seed=5)
    for r in (0.3, 0.9, 0.4):
        a.update(SCALE, a.choose(SCALE), r)
    b = ParamPolicy.from_state(a.state_dict())
    assert [a.choose(SCALE) for _ in range(5)] == [b.choose(SCALE) for _ in range(5)]


# ---- simulated reward ----

def test_expected_reward_is_a_probability_for_every_predefined_mr():
    sim = SimulatedRewardProvider()
    for mr in KB.values():
        for p in [{}] + [dict(c) for c in param_combinations(mr)]:
            assert 0 < sim.expected(mr, p, ctx()) < 1


def test_every_transform_in_the_knowledge_base_has_a_profile():
    assert {m.transform.type for m in KB.values()} <= set(PROFILES)


def test_reward_depends_on_the_context():
    sim = SimulatedRewardProvider()
    assert sim.expected(BLUR, {"kernel": 7}, ctx(small=0.9)) > sim.expected(BLUR, {"kernel": 7}, ctx(small=0.1))
    assert sim.expected(BRIGHT, {"factor": 0.6}, ctx(brightness=0.1)) > sim.expected(BRIGHT, {"factor": 0.6}, ctx(brightness=0.5))
    assert sim.expected(ROTATE, {"angle": 20}, ctx(border=0.5)) > sim.expected(ROTATE, {"angle": 20}, ctx(border=0.0))


def test_strength_has_a_sweet_spot_and_best_expected_is_the_maximum():
    sim = SimulatedRewardProvider()
    c = ctx()
    by_angle = {a: sim.expected(ROTATE, {"angle": a}, c) for a in (-30, -20, -10, -5, 5, 10, 20, 30)}
    assert by_angle[30] > by_angle[5] and by_angle[20] > by_angle[5]
    assert sim.best_expected(ROTATE, c) == pytest.approx(max(by_angle.values()))


def test_noise_is_seeded_by_step_and_rewards_stay_in_range():
    a, b = SimulatedRewardProvider(seed=3, noise=0.2), SimulatedRewardProvider(seed=3, noise=0.2)
    c = ctx()
    assert a.reward(SCALE, {"scale": 0.7}, c, step=4) == b.reward(SCALE, {"scale": 0.7}, c, step=4)
    assert a.reward(SCALE, {"scale": 0.7}, c, step=4) != a.reward(SCALE, {"scale": 0.7}, c, step=5)
    assert all(0 <= a.reward(SCALE, {"scale": 0.7}, c, step=s) <= 1 for s in range(200))
    assert SimulatedRewardProvider(seed=3).reward(SCALE, {"scale": 0.7}, c, 0) != SimulatedRewardProvider(seed=4).reward(SCALE, {"scale": 0.7}, c, 0)


def test_zero_noise_reward_equals_expected():
    sim = SimulatedRewardProvider(noise=0.0)
    assert sim.reward(BLUR, {"kernel": 9}, ctx(), 0) == pytest.approx(sim.expected(BLUR, {"kernel": 9}, ctx()))
