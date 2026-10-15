import copy
import json

import pytest

from amt.generation.fixer import improve
from amt.generation.generator import parse_reply
from amt.generation.llm_client import LLMError
from amt.generation.validator import validate_mr, validate_raw
from amt.knowledge.loaders import load_mr_knowledge_base

KB = load_mr_knowledge_base()


def raw_of(mr_id):
    mr = next(m for m in KB if m.mr_id == mr_id)
    d = mr.model_dump(exclude_none=True)
    d["mr_id"], d["source"], d["status"] = "MR-GEN-0001", "llm_generated", "candidate"
    d["generator"] = {"model": "stub", "prompt_template": "mr_infer_v1", "iteration": 1}
    d.pop("origin", None)
    return d


def mutate(mr_id, fn):
    d = raw_of(mr_id)
    fn(d)
    return d


@pytest.mark.parametrize("mr", KB, ids=lambda m: m.mr_id)
def test_every_seed_mr_passes_validation(mr):
    assert validate_mr(mr).ok, validate_mr(mr).errors


def errors(d):
    return " | ".join(validate_raw(d)[1].errors)


def test_schema_failure_reported_as_syntax_error():
    mr, rep = validate_raw({"name": "x"})
    assert mr is None and rep.syntax_errors and not rep.ok


def test_unsupported_transform_and_bad_params():
    assert "not supported" in errors(mutate("MR-PRE-003", lambda d: d["transform"].update(type="warp_speed")))
    assert "missing ['angle']" in errors(mutate("MR-PRE-005", lambda d: d["transform"].update(params={})))
    assert "not a parameter" in errors(mutate("MR-PRE-005", lambda d: d["transform"]["param_space"].update(speed=[1])))
    assert "not in param_space" in errors(mutate("MR-PRE-005", lambda d: d["transform"]["params"].update(angle=7)))


def test_values_outside_semantic_range_rejected():
    def f(d):
        d["transform"]["param_space"]["angle"] = [10, 170]
    assert "semantics-preserving range" in errors(mutate("MR-PRE-005", f))


@pytest.mark.parametrize(
    "mr_id,key,values",
    [("MR-PRE-005", "angle", [0, 10]), ("MR-PRE-007", "scale", [0.9, 1.0]), ("MR-PRE-006", "factor", [1.0, 1.2])],
)
def test_identity_parameter_values_rejected(mr_id, key, values):
    def f(d):
        d["transform"]["param_space"][key] = values
        d["transform"]["params"][key] = values[1]
    assert "tests nothing" in errors(mutate(mr_id, f))


def test_unexecutable_transform_detected():
    def f(d):
        d["transform"]["params"]["kernel"] = 4
        d["transform"]["param_space"]["kernel"] = [4, 5]
    assert "fails with params" in errors(mutate("MR-PRE-001", f))


def test_frame_condition_checks():
    def eq_without_boxes(d):
        d["transform"]["affects_boxes"] = False
    msg = errors(mutate("MR-PRE-003", eq_without_boxes))
    assert "equivariant relation needs" in msg and "moves objects but affects_boxes is false" in msg

    def inv_with_boxes(d):
        d["transform"]["affects_boxes"] = True
        d["relation"]["box_mapping"] = "mirror_x"
    msg = errors(mutate("MR-PRE-002", inv_with_boxes))
    assert "invariant relation needs" in msg and "does not move objects" in msg

    def mapping_mismatch(d):
        d["relation"]["box_mapping"] = "identity"
    assert "cannot be 'identity'" in errors(mutate("MR-PRE-003", mapping_mismatch))


def test_class_and_threshold_rules():
    def bad_classes(d):
        d["applicability"]["target_classes"] = [5, 12]
    assert "not VisDrone classes" in errors(mutate("MR-PRE-007", bad_classes))

    def vacuous(d):
        d["relation"]["compare"]["min_f1_agreement"] = 0.2
    assert "vacuous" in errors(mutate("MR-PRE-003", vacuous))

    def wrong_metric(d):
        d["relation"]["compare"] = {"min_f1_agreement": 0.8}
    assert "must set compare.min_recall_of_source" in errors(mutate("MR-PRE-007", wrong_metric))

    def not_subset(d):
        d["relation"]["compare"]["restrict_to_classes"] = [1]
        d["applicability"]["target_classes"] = [9]
    assert "subset" in errors(mutate("MR-PRE-007", not_subset))

    assert "snake_case" in errors(mutate("MR-PRE-003", lambda d: d.update(name="Flip It")))


# ---- fixer -------------------------------------------------------------------------------


class ScriptedClient:
    model = "stub"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, json_mode=False, temperature=None, seed=None):
        self.calls.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


def broken_flip():
    return mutate("MR-PRE-003", lambda d: d["transform"].update(type="warp_speed"))


def fixed_flip():
    return raw_of("MR-PRE-003")


def test_valid_candidate_needs_no_llm_call():
    c = ScriptedClient([])
    out = improve(raw_of("MR-PRE-003"), c)
    assert out.accepted and out.fix_iterations == 0 and c.calls == []
    assert out.mr.status == "validated" and out.mr.validation.syntax_ok


def test_fixer_repairs_in_one_iteration_and_keeps_id():
    c = ScriptedClient([fixed_flip()])
    out = improve(broken_flip(), c)
    assert out.accepted and out.fix_iterations == 1 and out.rank_history == [1, 0]
    assert out.mr.mr_id == "MR-GEN-0001" and out.mr.generator.iteration == 2
    assert "not supported" in c.calls[0][1]["content"]
    assert out.stop_reason == "fixed"


def test_stops_when_fix_does_not_improve_and_rejects():
    c = ScriptedClient([broken_flip(), fixed_flip()])
    out = improve(broken_flip(), c, max_iterations=3)
    assert not out.accepted and out.fix_iterations == 1 and len(c.calls) == 1
    assert out.raw["status"] == "rejected" and out.raw["validation"]["errors"]
    assert "did not improve" in out.stop_reason


def test_max_iterations_respected_with_gradual_improvement():
    two_errors = mutate("MR-PRE-003", lambda d: (d["transform"].update(affects_boxes=False), d.update(name="Bad Name")))
    one_error = mutate("MR-PRE-003", lambda d: d.update(name="Bad Name"))
    c = ScriptedClient([one_error, fixed_flip()])
    out = improve(two_errors, c, max_iterations=1)
    assert not out.accepted and out.fix_iterations == 1 and "max_iterations" in out.stop_reason
    assert out.rank_history[0] > out.rank_history[1]


def test_llm_failure_or_garbage_ends_loop_without_crashing():
    for reply in (LLMError("down"), "not json at all"):
        out = improve(broken_flip(), ScriptedClient([reply]))
        assert not out.accepted and "fixer failed" in out.stop_reason


def test_schema_failed_raw_can_be_fixed():
    b = parse_reply(json.dumps({"mrs": [{"name": "flip_it", "transform": {"type": "flip_horizontal"}}]}), "stub")
    cand = b.candidates[0]
    assert cand.mr is None
    out = improve(cand.raw, ScriptedClient([fixed_flip()]))
    assert out.accepted


def test_input_is_not_mutated():
    raw = broken_flip()
    snapshot = copy.deepcopy(raw)
    improve(raw, ScriptedClient([fixed_flip()]))
    assert raw == snapshot
