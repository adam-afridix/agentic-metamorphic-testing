import json

import pytest

from amt.generation.generator import MRGenerator, extract_json, parse_reply
from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge

GOOD = {
    "name": "altitude_scale_down_large_vehicles",
    "description": "Shrink and pad; large vehicles should still be found.",
    "transform": {"type": "scale_and_pad", "params": {"scale": 0.7}, "param_space": {"scale": [0.6, 0.7, 0.8]}, "affects_boxes": True},
    "relation": {
        "type": "subset_preserving",
        "box_mapping": "scale_about_center",
        "compare": {"restrict_to_classes": [6, 9], "min_recall_of_source": 0.8},
    },
    "applicability": {"image_conditions": ["contains_large_vehicles"], "target_classes": [6, 9]},
    "visdrone_rationale": "Altitude changes object scale.",
    "tags": ["geometric", "scale"],
    # fields the pipeline must overwrite
    "mr_id": "MR-PRE-001",
    "source": "predefined",
    "status": "validated",
}
BAD = {"name": "broken", "transform": {"type": "flip_horizontal"}}  # missing description and relation


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": 1}\n```\nDone') == {"a": 1}
    assert extract_json('prefix {"a": [1, 2]} suffix') == {"a": [1, 2]}
    assert extract_json("noise [1, 2]") == [1, 2]
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_parse_reply_stamps_pipeline_fields_over_llm_values():
    b = parse_reply(json.dumps({"mrs": [GOOD]}), "qwen3:4b", start_counter=7)
    assert b.parse_error is None and len(b.candidates) == 1
    mr = b.candidates[0].mr
    assert mr.mr_id == "MR-GEN-0007" and mr.source == "llm_generated" and mr.status == "candidate"
    assert mr.generator.model == "qwen3:4b" and mr.generator.prompt_template == "mr_infer_v1"


def test_schema_failures_are_kept_with_errors():
    b = parse_reply(json.dumps({"mrs": [GOOD, BAD]}), "m")
    assert [c.mr is not None for c in b.candidates] == [True, False]
    bad = b.candidates[1]
    assert bad.raw["mr_id"] == "MR-GEN-0002"
    assert any("relation" in e for e in bad.schema_errors) and any("description" in e for e in bad.schema_errors)


def test_accepts_list_and_single_object_and_reports_garbage():
    assert len(parse_reply(json.dumps([GOOD, GOOD]), "m").candidates) == 2
    assert len(parse_reply(json.dumps(GOOD), "m").candidates) == 1
    b = parse_reply("I cannot help with that", "m")
    assert b.candidates == [] and "no JSON" in b.parse_error


class StubClient:
    model = "stub"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def chat(self, messages, json_mode=False, temperature=None, seed=None):
        self.calls.append((messages, json_mode, seed))
        return self.reply


def test_generator_uses_json_mode_avoids_existing_names_and_advances_ids():
    kb = load_mr_knowledge_base()
    client = StubClient(json.dumps({"mrs": [GOOD]}))
    gen = MRGenerator(client, load_visdrone_knowledge(), kb)
    first = gen.generate(n=1, seed=5)
    second = gen.generate(n=1)
    assert first.candidates[0].raw["mr_id"] == "MR-GEN-0001"
    assert second.candidates[0].raw["mr_id"] == "MR-GEN-0002"
    messages, json_mode, seed = client.calls[0]
    assert json_mode and seed == 5
    assert kb[0].name in messages[1]["content"]
