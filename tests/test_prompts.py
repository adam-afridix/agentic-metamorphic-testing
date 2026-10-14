from amt.core.transforms import REGISTRY
from amt.generation.prompts import (
    build_fix_messages,
    build_generation_messages,
    mr_for_prompt,
    select_examples,
)
from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge

KB = load_mr_knowledge_base()
K = load_visdrone_knowledge()


def user_text(msgs):
    return msgs[1]["content"]


def test_detailed_prompt_has_knowledge_examples_catalog_and_rules():
    t = user_text(build_generation_messages(K, KB, n=2, n_examples=2))
    assert "Propose 2 NEW" in t and "UAV" in t
    assert "Existing MRs" in t and "Available transforms" in t and "subset_preserving" in t
    for name in REGISTRY:
        assert name in t


def test_ablation_flags_remove_parts():
    no_ex = user_text(build_generation_messages(K, KB, include_examples=False))
    assert "Existing MRs" not in no_ex and "UAV" in no_ex
    no_k = user_text(build_generation_messages(K, KB, include_knowledge=False))
    assert "Domain knowledge" not in no_k and "Existing MRs" in no_k
    none = user_text(build_generation_messages(K, KB, include_examples=False, include_knowledge=False))
    assert "Domain knowledge" not in none and "Existing MRs" not in none and "Available transforms" in none


def test_examples_are_deterministic_and_type_diverse():
    a = [m.mr_id for m in select_examples(KB, 4, seed=3)]
    assert a == [m.mr_id for m in select_examples(KB, 4, seed=3)]
    types = [m.transform.type for m in select_examples(KB, 4, seed=3)]
    assert len(set(types)) == 4


def test_prompt_view_hides_bookkeeping_and_nulls():
    view = mr_for_prompt(KB[2])
    assert "mr_id" not in view and "status" not in view and "source" not in view
    assert "param_space" not in view["transform"]  # flip has none; None values are dropped
    assert view["name"] == KB[2].name


def test_existing_names_and_focus_are_included():
    t = user_text(build_generation_messages(K, KB, existing_names=["b_name", "a_name"], focus="night scenes"))
    assert "a_name, b_name" in t and "night scenes" in t


def test_fix_prompt_lists_errors_and_the_mr():
    msgs = build_fix_messages({"name": "x"}, ["transform type 'warp' is not supported"])
    assert "'warp' is not supported" in user_text(msgs) and '"name": "x"' in user_text(msgs)
