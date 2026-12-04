"""Input/output records and allowlist checks for generated MR candidates."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SceneDescription(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    image_id: str
    scene_summary: str = Field(min_length=1, max_length=500)
    object_layout: str = Field(min_length=1, max_length=700)
    visual_conditions: str = Field(min_length=1, max_length=600)
    test_considerations: list[str] = Field(min_length=1, max_length=6)
    uncertainties: list[str] = Field(max_length=6)


class CandidateMR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mr_id: str = Field(min_length=1, max_length=80)
    type: Literal["code_image", "flux_masked_edit", "instruct_edit", "video_sequence"]
    gherkin: str = Field(min_length=20, max_length=1200)
    parameters: dict[str, Any]
    expected: dict[str, str]

    @model_validator(mode="after")
    def check_expected_fields(self) -> "CandidateMR":
        if "class_change" not in self.expected or "annotation_rule" not in self.expected:
            raise ValueError("expected must include class_change and annotation_rule")
        if self.expected["class_change"] not in {"preserve", "add", "remove", "specified"}:
            raise ValueError("unsupported expected.class_change")
        return self


class ImageCandidateSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_id: str
    candidates: list[CandidateMR] = Field(min_length=3, max_length=5)


class SingleCandidateProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str
    candidates: list[CandidateMR] = Field(min_length=1, max_length=1)


class GenerationResult(ImageCandidateSet):
    scene_description: SceneDescription | None = None
    retrieved_mr_ids: list[str]
    candidate_models: dict[str, str] | None = None


class SelectionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    selected_candidate_id: str | None
    reason: str = Field(min_length=1, max_length=600)


class ScenarioAlignmentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    scenario_alignment: Literal["pass", "fail", "needs_review"]
    reason: str = Field(min_length=1, max_length=600)


CODE_OPS = {
    "horizontal_flip": set(),
    "vertical_flip": set(),
    "rotate": {"angle_degrees", "border_policy"},
    "resize": {"target_width", "target_height"},
    "crop": {"x", "y", "width", "height", "partial_box_policy"},
    "translate": {"offset_x", "offset_y", "border_policy"},
    "brightness": {"factor"},
    "contrast": {"factor"},
    "saturation": {"factor"},
    "grayscale": set(),
    "gaussian_blur": {"kernel_size"},
    "gaussian_noise": {"standard_deviation"},
    "jpeg_compression": {"quality"},
}


def validate_integer_parameter(parameters: dict, key: str) -> None:
    value = parameters[key]
    try:
        integer = int(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if isinstance(value, bool) or (not isinstance(value, str) and integer != value):
        raise ValueError(f"{key} must be an integer")


def validate_candidate(mr: CandidateMR, *, image_width: int | None = None,
                       image_height: int | None = None) -> None:
    """Reject unsupported operations and parameter keys before saving."""
    p = mr.parameters
    if mr.type == "code_image":
        op = p.get("operation")
        if op not in CODE_OPS:
            raise ValueError(f"unsupported code_image operation: {op!r}")
        allowed = {"operation", *CODE_OPS[op]}
        extra = set(p) - allowed
        missing = CODE_OPS[op] - set(p)
        if extra or missing:
            raise ValueError(f"{op}: extra={sorted(extra)}, missing={sorted(missing)}")
        integer_fields = CODE_OPS[op] - {"factor", "standard_deviation", "angle_degrees",
                                         "border_policy", "partial_box_policy"}
        for key in sorted(integer_fields):
            validate_integer_parameter(p, key)
        if op == "rotate" and p["angle_degrees"] not in {-10, -5, 5, 10}:
            raise ValueError("rotate angle must be one of -10, -5, 5, 10 degrees")
        if op in {"brightness", "contrast", "saturation"} and not 0.7 <= float(p["factor"]) <= 1.3:
            raise ValueError(f"{op} factor must be between 0.7 and 1.3")
        if op == "gaussian_blur" and int(p["kernel_size"]) not in {3, 5, 7, 9}:
            raise ValueError("gaussian_blur kernel_size must be 3, 5, 7, or 9")
        if op == "gaussian_noise" and not 1 <= float(p["standard_deviation"]) <= 15:
            raise ValueError("gaussian_noise standard_deviation must be between 1 and 15")
        if op == "jpeg_compression" and not 30 <= int(p["quality"]) <= 95:
            raise ValueError("jpeg_compression quality must be between 30 and 95")
        if op == "crop":
            if any(int(p[key]) < 0 for key in ("x", "y")) or any(int(p[key]) <= 0 for key in ("width", "height")):
                raise ValueError("crop coordinates must be nonnegative and dimensions positive")
            if p["partial_box_policy"] not in {"exclude", "clip_and_keep"}:
                raise ValueError("crop partial_box_policy must be 'exclude' or 'clip_and_keep'")
            if image_width is not None and int(p["x"]) + int(p["width"]) > image_width:
                raise ValueError("crop extends beyond the image width")
            if image_height is not None and int(p["y"]) + int(p["height"]) > image_height:
                raise ValueError("crop extends beyond the image height")
        if op == "resize":
            if int(p["target_width"]) <= 0 or int(p["target_height"]) <= 0:
                raise ValueError("resize target dimensions must be positive")
        if op in {"rotate", "translate"} and "border_policy" in p and p["border_policy"] not in {"reflect", "constant", "replicate"}:
            raise ValueError("unsupported border_policy")
    elif mr.type == "flux_masked_edit":
        if p.get("operation") not in {"insert", "remove", "replace", "local_attribute_change"}:
            raise ValueError("unsupported FLUX operation")
        if not p.get("prompt") or not p.get("class_name"):
            raise ValueError("FLUX candidate requires prompt and class_name")
        if p.get("operation") in {"insert", "replace"} and int(p.get("count", 0)) < 1:
            raise ValueError("FLUX insert/replace requires a positive object count")
    elif mr.type == "instruct_edit":
        if p.get("operation") not in {"change_weather", "change_lighting", "change_appearance"}:
            raise ValueError("unsupported InstructPix2Pix operation")
        instruction = p.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruct_edit candidate requires a nonempty text instruction")
    elif mr.type == "video_sequence":
        if p.get("operation") not in {"change_scene_condition", "temporal_object_edit"}:
            raise ValueError("unsupported video operation")
        if not p.get("instruction"):
            raise ValueError("video_sequence candidate requires instruction")

