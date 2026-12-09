"""Constrain how Ollama drafts an MR for a particular labeled image."""

from collections import defaultdict

from .records import CODE_OPS, CandidateMR
from .visdrone_test_loader import CLASS_NAMES, TestImage


TEXT = {"type": "string", "minLength": 1}
POSITIVE_INTEGER = {"type": "integer", "minimum": 1}

CODE_VALUES = {
    "angle_degrees": {"enum": [-10, -5, 5, 10]},
    "border_policy": {"enum": ["reflect", "constant", "replicate"]},
    "partial_box_policy": {"enum": ["exclude", "clip_and_keep"]},
    "factor": {"type": "number", "minimum": 0.7, "maximum": 1.3},
    "standard_deviation": {"type": "number", "minimum": 1, "maximum": 15},
    "kernel_size": {"enum": [3, 5, 7, 9]},
    "quality": {"type": "integer", "minimum": 30, "maximum": 95},
    **{key: POSITIVE_INTEGER for key in ("width", "height", "target_width", "target_height")},
    **{key: {"type": "integer", "minimum": 0} for key in ("x", "y")},
}
EDIT_TEXT = {"clip_before": TEXT, "clip_after": TEXT}


def closed_object(properties: dict) -> dict:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def generation_schema(image: TestImage, *, single_candidate: bool, prefer_automatic_oracle: bool = False) -> dict:
    base = CandidateMR.model_json_schema()["properties"]
    candidate_ids = ["1"] if single_candidate else [str(index) for index in range(1, 6)]
    code_values = CODE_VALUES
    if prefer_automatic_oracle:
        code_values = {**CODE_VALUES, "border_policy": {"const": "constant"},
                       "partial_box_policy": {"const": "clip_and_keep"}}

    def candidate(kind: str, parameters: dict, class_change: str) -> dict:
        return closed_object({
            "mr_id": {"enum": candidate_ids},
            "type": {"const": kind},
            "gherkin": base["gherkin"],
            "parameters": parameters,
            "expected": closed_object({"class_change": {"const": class_change}, "annotation_rule": TEXT}),
        })

    variants = [
        candidate("code_image", {"anyOf": [
            closed_object({"operation": {"const": operation}, **{
                field: code_values.get(field, {"type": "integer"}) for field in sorted(fields)
            }}) for operation, fields in CODE_OPS.items()
        ]}, "preserve"),
        candidate("instruct_edit", closed_object({
            "operation": {"enum": ["change_weather", "change_lighting", "change_appearance"]},
            "instruction": TEXT, **EDIT_TEXT,
        }), "preserve"),
    ]

    def flux(operation: str, class_name: dict, **fields: dict) -> dict:
        return closed_object({
            "operation": {"const": operation}, "class_name": class_name,
            **fields, "prompt": TEXT, **EDIT_TEXT,
        })

    # Keep FLUX class selection textual. The optional numeric class ID is
    # redundant, and saved/legacy inputs still use the validator's ID check.
    classes = {"enum": CLASS_NAMES}
    variants.append(candidate("flux_masked_edit", flux(
        "insert", classes, count=POSITIVE_INTEGER, placement={"const": "select_clear_region"},
    ), "add"))

    targets_by_class: dict[str, list[str]] = defaultdict(list)
    for instance in image.instances:
        if instance["class_name"] in CLASS_NAMES:
            targets_by_class[instance["class_name"]].append(instance["instance_ref"])
    if targets_by_class:
        all_refs = [ref for refs in targets_by_class.values() for ref in refs]
        variants.append(candidate("flux_masked_edit", flux(
            "replace", classes, target_ref={"enum": all_refs}, count={"const": 1},
        ), "specified"))
        for operation, class_change in (("remove", "remove"), ("local_attribute_change", "preserve")):
            params = [
                flux(operation, {"const": class_name}, target_ref={"enum": refs})
                for class_name, refs in targets_by_class.items()
            ]
            variants.append(candidate("flux_masked_edit", {"anyOf": params}, class_change))

    schema = {"anyOf": variants}
    if single_candidate:
        return schema
    return closed_object({
        "image_id": {"const": image.image_id},
        "candidates": {"type": "array", "items": schema, "minItems": 3, "maxItems": 5},
    })
