import json

import pytest

from amt.core.config import load_config

from amt.knowledge.loaders import knowledge_summary, load_mr_knowledge_base, load_visdrone_knowledge


def test_mr_knowledge_base_loads_and_is_all_validated_predefined():
    mrs = load_mr_knowledge_base()
    assert len(mrs) >= 8
    assert all(m.source == "predefined" and m.status == "validated" for m in mrs)


def test_parameterised_mrs_have_current_value_in_param_space():
    for m in load_mr_knowledge_base():
        space = m.transform.param_space
        if space:
            for k, v in m.transform.params.items():
                assert v in space[k], m.mr_id


def test_duplicate_ids_rejected(tmp_path):
    entry = json.load(open(load_config()["paths"]["mr_knowledge_base"], encoding="utf-8"))[0]
    p = tmp_path / "kb.json"
    p.write_text(json.dumps([entry, entry]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_mr_knowledge_base(p)


def test_visdrone_knowledge_and_summary():
    k = load_visdrone_knowledge()
    assert k["classes"]["9"] == "bus"
    assert k["class_groups"]["large_vehicles"] == [5, 6, 9]
    s = knowledge_summary(k)
    assert "UAV" in s and "bus" in s
