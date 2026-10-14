"""Shared data models used by every module (MR schema, detections, results)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

RelationType = Literal["equivariant", "invariant", "subset_preserving"]
MRSource = Literal["predefined", "llm_generated"]
MRStatus = Literal["candidate", "validated", "rejected"]


class Transform(BaseModel):
    type: str
    params: dict = Field(default_factory=dict)
    # e.g. {"scale": [0.5, 0.6, ...]}; None means the MR has no configurable parameter
    param_space: dict[str, list] | None = None
    affects_boxes: bool = False


class Compare(BaseModel):
    match_iou_threshold: float = Field(0.5, gt=0, le=1)
    class_must_match: bool = True
    restrict_to_classes: list[int] | None = None
    min_f1_agreement: float | None = Field(None, ge=0, le=1)
    min_recall_of_source: float | None = Field(None, ge=0, le=1)


class Relation(BaseModel):
    type: RelationType
    box_mapping: str = "identity"
    compare: Compare = Field(default_factory=Compare, validate_default=True)
    violation_if: str = ""

    @field_validator("compare")
    @classmethod
    def _needs_threshold(cls, v: Compare):
        if v.min_f1_agreement is None and v.min_recall_of_source is None:
            raise ValueError("compare needs min_f1_agreement or min_recall_of_source")
        return v


class Applicability(BaseModel):
    image_conditions: list[str] = Field(default_factory=list)
    target_classes: Literal["all"] | list[int] = "all"


class GeneratorInfo(BaseModel):
    model: str
    prompt_template: str
    iteration: int = 1


class ValidationReport(BaseModel):
    syntax_ok: bool | None = None
    transform_executable: bool | None = None
    frame_condition_ok: bool | None = None
    fix_iterations: int = 0
    errors: list[str] = Field(default_factory=list)


class MetamorphicRelation(BaseModel):
    mr_id: str
    name: str
    source: MRSource
    description: str
    transform: Transform
    relation: Relation
    applicability: Applicability = Field(default_factory=Applicability)
    visdrone_rationale: str = ""
    tags: list[str] = Field(default_factory=list)
    status: MRStatus = "candidate"
    origin: str | None = None
    generator: GeneratorInfo | None = None
    validation: ValidationReport | None = None
    signature: list[str] | None = None


class Detection(BaseModel):
    """One detection, box in absolute pixels as [x1, y1, x2, y2]. cls is a VisDrone id."""
    box: tuple[float, float, float, float]
    cls: int
    conf: float = 1.0


class GroundTruthBox(BaseModel):
    """VisDrone annotation. cls 0 = ignored region, 1-10 classes, 11 = others."""
    box: tuple[float, float, float, float]
    cls: int
    truncation: int = 0
    occlusion: int = 0


class ExecutionResult(BaseModel):
    mr_id: str
    params: dict
    image_id: str
    applicable: bool
    violation: bool
    metric_name: str
    metric_value: float | None
    n_source: int
    n_followup: int
    evidence: dict = Field(default_factory=dict)
