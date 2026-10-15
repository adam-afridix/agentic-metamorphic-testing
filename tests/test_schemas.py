import pytest
from pydantic import ValidationError

from amt.core.schemas import MetamorphicRelation

FLIP = {
    "mr_id": "MR-PRE-003",
    "name": "horizontal_flip_equivariance",
    "source": "predefined",
    "description": "Mirror left-right.",
    "transform": {"type": "flip_horizontal", "affects_boxes": True},
    "relation": {
        "type": "equivariant",
        "box_mapping": "mirror_x",
        "compare": {"min_f1_agreement": 0.9},
    },
    "status": "validated",
}


def test_parses_valid_mr_with_defaults():
    mr = MetamorphicRelation.model_validate(FLIP)
    assert mr.relation.compare.match_iou_threshold == 0.5
    assert mr.applicability.target_classes == "all"
    assert mr.transform.param_space is None


def test_candidate_with_param_space_and_class_list():
    d = {
        **FLIP,
        "mr_id": "MR-GEN-0017",
        "source": "llm_generated",
        "status": "candidate",
        "generator": {"model": "qwen3:4b", "prompt_template": "mr_infer_v1"},
        "transform": {
            "type": "scale_and_pad",
            "params": {"scale": 0.7},
            "param_space": {"scale": [0.5, 0.7, 0.9]},
        },
        "relation": {
            "type": "subset_preserving",
            "compare": {"restrict_to_classes": [6, 9], "min_recall_of_source": 0.85},
        },
        "applicability": {"target_classes": [6, 9]},
    }
    mr = MetamorphicRelation.model_validate(d)
    assert mr.generator.iteration == 1
    assert mr.relation.compare.restrict_to_classes == [6, 9]


def test_rejects_unknown_relation_type():
    bad = {**FLIP, "relation": {"type": "magic", "compare": {"min_f1_agreement": 0.9}}}
    with pytest.raises(ValidationError):
        MetamorphicRelation.model_validate(bad)


def test_rejects_relation_without_threshold():
    bad = {**FLIP, "relation": {"type": "invariant"}}
    with pytest.raises(ValidationError):
        MetamorphicRelation.model_validate(bad)
