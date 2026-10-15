import numpy as np
import pytest

from amt.bandit.context import ContextFeatures
from amt.bandit.eligibility import eligible_mrs, ineligibility_reasons, is_eligible, unchecked_conditions
from amt.bandit.linucb import DisjointLinUCB
from amt.knowledge.loaders import load_mr_knowledge_base

KB = load_mr_knowledge_base()


def ctx(large=0.0, small=0.5, border=0.1, brightness=0.35, n=10, classes=(4,)):
    return ContextFeatures(large, small, 1 - small, 0.0, border, brightness, n, frozenset(classes))


def mr(i=6, **over):
    return KB[i].model_copy(update=over)


# ---- LinUCB ----

def test_unseen_arms_get_an_exploration_bonus_and_no_mean():
    bandit = DisjointLinUCB(dim=2, alpha=1.0)
    s = bandit.score("a", np.array([1.0, 0.0]))
    assert s.mean == 0.0 and s.bonus > 0 and s.pulls == 0


def test_bonus_shrinks_as_an_arm_is_pulled():
    bandit = DisjointLinUCB(dim=2)
    x = np.array([0.5, 0.5])
    before = bandit.score("a", x).bonus
    for _ in range(20):
        bandit.update("a", x, 0.5)
    assert bandit.score("a", x).bonus < before / 3


def test_update_only_changes_the_chosen_arm():
    bandit = DisjointLinUCB(dim=2)
    x = np.array([1.0, 0.0])
    bandit.scores(x, ["a", "b"])
    bandit.update("a", x, 1.0)
    assert bandit.arms["a"].pulls == 1 and bandit.arms["b"].pulls == 0
    assert bandit.score("b", x).mean == 0.0


def test_every_arm_is_tried_before_any_is_repeated_when_rewards_are_equal():
    bandit = DisjointLinUCB(dim=1, alpha=1.0, seed=1)
    x, seen = np.array([1.0]), []
    for _ in range(3):
        arm, _ = bandit.select(x, ["a", "b", "c"])
        bandit.update(arm, x, 0.5)
        seen.append(arm)
    assert sorted(seen) == ["a", "b", "c"]


def test_learns_which_arm_is_best_in_each_context():
    """Arm 'big' pays when feature 0 is on, arm 'small' pays when it is off."""
    rng = np.random.default_rng(0)
    bandit = DisjointLinUCB(dim=1, alpha=0.5, seed=0)
    payoff = {("big", 1.0): 0.9, ("big", 0.0): 0.1, ("small", 1.0): 0.1, ("small", 0.0): 0.9}
    correct = []
    for t in range(400):
        f = float(rng.integers(2))
        x = np.array([f])
        arm, _ = bandit.select(x, ["big", "small"])
        bandit.update(arm, x, payoff[(arm, f)] + rng.normal(0, 0.05))
        if t >= 300:
            correct.append(arm == ("big" if f == 1.0 else "small"))
    assert np.mean(correct) > 0.9


def test_selection_is_limited_to_the_offered_arms():
    bandit = DisjointLinUCB(dim=1)
    for _ in range(5):
        bandit.update("great", np.array([1.0]), 1.0)
    arm, scores = bandit.select(np.array([1.0]), ["ok", "fine"])
    assert arm in {"ok", "fine"} and set(scores) == {"ok", "fine"}


def test_same_seed_gives_the_same_choices():
    def run():
        bandit = DisjointLinUCB(dim=1, seed=7)
        return [bandit.select(np.array([1.0]), ["a", "b", "c", "d"])[0] for _ in range(6)]

    assert run() == run()


def test_state_round_trip_preserves_scores_and_rng():
    bandit = DisjointLinUCB(dim=2, alpha=0.7, seed=3)
    x = np.array([0.3, 0.9])
    for r in (0.2, 0.8, 0.5):
        bandit.update("a", x, r)
    clone = DisjointLinUCB.from_state(bandit.state_dict())
    assert clone.score("a", x) == bandit.score("a", x)
    assert clone.select(x, ["a", "b", "c"])[0] == bandit.select(x, ["a", "b", "c"])[0]


def test_wrong_context_size_and_empty_arm_list_are_errors():
    bandit = DisjointLinUCB(dim=3)
    with pytest.raises(ValueError):
        bandit.score("a", np.zeros(2))
    with pytest.raises(ValueError):
        bandit.select(np.zeros(3), [])


# ---- eligibility ----

def test_predefined_mrs_are_eligible_for_a_plain_image():
    assert len(eligible_mrs(KB, ctx())) == len(KB)


def test_only_validated_mrs_are_eligible():
    assert not is_eligible(mr(status="candidate"), ctx())
    assert "status" in ineligibility_reasons(mr(status="rejected"), ctx())[0]


def test_conditions_are_checked_against_the_context():
    night = mr().model_copy(update={"applicability": mr().applicability.model_copy(update={"image_conditions": ["night"]})})
    assert is_eligible(night, ctx(brightness=0.1)) and not is_eligible(night, ctx(brightness=0.4))
    dense = night.model_copy(update={"applicability": night.applicability.model_copy(update={"image_conditions": ["high_density"]})})
    assert is_eligible(dense, ctx(n=40)) and not is_eligible(dense, ctx(n=5))


def test_negated_conditions_and_unknown_ones():
    app = mr().applicability
    not_night = mr().model_copy(update={"applicability": app.model_copy(update={"image_conditions": ["no_night"]})})
    assert is_eligible(not_night, ctx(brightness=0.4)) and not is_eligible(not_night, ctx(brightness=0.1))
    odd = mr().model_copy(update={"applicability": app.model_copy(update={"image_conditions": ["no_occlusion"]})})
    assert is_eligible(odd, ctx()) and unchecked_conditions(odd, ctx()) == ["no_occlusion"]


def test_target_classes_must_be_detected():
    app = mr().applicability
    trucks = mr().model_copy(update={"applicability": app.model_copy(update={"target_classes": [6, 9]})})
    assert not is_eligible(trucks, ctx(classes=(4,))) and is_eligible(trucks, ctx(classes=(4, 6)))
    assert "target classes" in ineligibility_reasons(trucks, ctx(classes=()))[0]
