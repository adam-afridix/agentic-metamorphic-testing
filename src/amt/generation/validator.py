"""Quality checks for MR candidates (syntax, executability, frame condition).

Mirrors the evaluation tasks of Canizares et al.: a quality rank of 0 means no problems; any other
value is the number of problems found. The error messages are what the fixer sends back to the LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from pydantic import ValidationError

from amt.core.schemas import MetamorphicRelation, ValidationReport
from amt.core.transforms import REGISTRY, apply_transform, is_supported, required_params

from .generator import schema_error_messages

BOX_MAPPINGS = {"identity", "mirror_x", "mirror_y", "affine", "scale_about_center"}
VISDRONE_CLASSES = set(range(1, 11))
MIN_THRESHOLD = 0.5  # below this the relation is nearly vacuous

# (transform type, param) -> (low, high). Values outside change the meaning of the scene.
PARAM_BOUNDS = {
    ("rotate", "angle"): (-45, 45),
    ("shear", "degrees"): (-30, 30),
    ("scale_and_pad", "scale"): (0.3, 1.0),
    ("brightness", "factor"): (0.3, 2.0),
    ("gaussian_blur", "kernel"): (1, 15),
}

# Parameter values at which the transform changes nothing, so the MR would test nothing.
IDENTITY_VALUES = {
    ("rotate", "angle"): 0,
    ("shear", "degrees"): 0,
    ("scale_and_pad", "scale"): 1.0,
    ("brightness", "factor"): 1.0,
    ("gaussian_blur", "kernel"): 1,
}

_SNAKE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")


def _synthetic_image() -> np.ndarray:
    img = np.zeros((96, 128, 3), np.uint8)
    img[:, :, 1] = np.linspace(0, 255, 128, dtype=np.uint8)[None, :]
    img[20:60, 30:70] = 255
    return img


PROBE_BOX = np.array([[10.0, 20.0, 50.0, 60.0]])


@dataclass
class QualityReport:
    syntax_errors: list[str] = field(default_factory=list)
    executable_errors: list[str] = field(default_factory=list)
    frame_errors: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return self.syntax_errors + self.executable_errors + self.frame_errors

    @property
    def rank(self) -> int:
        """0 is top quality; otherwise the number of problems."""
        return len(self.errors)

    @property
    def ok(self) -> bool:
        return self.rank == 0


def _check_syntax(mr: MetamorphicRelation) -> list[str]:
    errs = []
    if not _SNAKE.match(mr.name):
        errs.append(f"name '{mr.name}' must be snake_case")
    if not mr.description.strip():
        errs.append("description is empty")
    if not mr.visdrone_rationale.strip():
        errs.append("visdrone_rationale is empty")
    if mr.relation.box_mapping not in BOX_MAPPINGS:
        errs.append(f"box_mapping '{mr.relation.box_mapping}' must be one of {sorted(BOX_MAPPINGS)}")

    cmp_ = mr.relation.compare
    classes = list(cmp_.restrict_to_classes or [])
    if isinstance(mr.applicability.target_classes, list):
        classes += mr.applicability.target_classes
    bad = sorted({c for c in classes if c not in VISDRONE_CLASSES})
    if bad:
        errs.append(f"class ids {bad} are not VisDrone classes 1-10")
    if (
        cmp_.restrict_to_classes
        and isinstance(mr.applicability.target_classes, list)
        and not set(cmp_.restrict_to_classes) <= set(mr.applicability.target_classes)
    ):
        errs.append("restrict_to_classes must be a subset of applicability.target_classes")

    needed = "min_recall_of_source" if mr.relation.type == "subset_preserving" else "min_f1_agreement"
    value = getattr(cmp_, needed)
    if value is None:
        errs.append(f"a {mr.relation.type} relation must set compare.{needed}")
    elif value < MIN_THRESHOLD:
        errs.append(f"compare.{needed}={value} is below {MIN_THRESHOLD}, which makes the relation vacuous")
    return errs


def _param_variants(mr: MetamorphicRelation) -> list[dict]:
    base = dict(mr.transform.params)
    variants = [base]
    for key, values in (mr.transform.param_space or {}).items():
        variants += [{**base, key: v} for v in values]
    return variants


def _check_executable(mr: MetamorphicRelation) -> list[str]:
    t = mr.transform
    if not is_supported(t.type):
        return [f"transform type '{t.type}' is not supported; choose one of {sorted(REGISTRY)}"]
    errs = []
    required = required_params(t.type)
    missing = [p for p in required if p not in t.params]
    if missing:
        errs.append(f"transform.params is missing {missing} required by {t.type}")
    for key in t.param_space or {}:
        if key not in required:
            errs.append(f"param_space key '{key}' is not a parameter of {t.type} (parameters: {list(required)})")
    for key, value in t.params.items():
        if t.param_space and key in t.param_space and value not in t.param_space[key]:
            errs.append(f"params {key}={value} is not in param_space {t.param_space[key]}")
    for (ttype, key), (lo, hi) in PARAM_BOUNDS.items():
        if ttype != t.type:
            continue
        values = [t.params[key]] if key in t.params else []
        values += (t.param_space or {}).get(key, [])
        out = [v for v in values if not isinstance(v, (int, float)) or not lo <= v <= hi]
        if out:
            errs.append(f"{key} values {out} are outside the semantics-preserving range [{lo}, {hi}]")
    for (ttype, key), identity in IDENTITY_VALUES.items():
        if ttype != t.type:
            continue
        values = ([t.params[key]] if key in t.params else []) + list((t.param_space or {}).get(key, []))
        if identity in values:
            errs.append(f"{key}={identity} leaves the image unchanged, so the MR tests nothing; remove it")
    if errs:
        return errs  # no point executing with broken parameters
    image = _synthetic_image()
    for params in _param_variants(mr):
        try:
            apply_transform(t.type, image, params)
        except Exception as e:  # noqa: BLE001 - any failure means the MR is not executable
            errs.append(f"transform {t.type} fails with params {params}: {e}")
            break
    return errs


def _check_frame(mr: MetamorphicRelation) -> list[str]:
    """Frame condition: the follow-up differs from the source only as the MR declares."""
    t, rel = mr.transform, mr.relation
    errs = []
    if rel.type == "equivariant" and not t.affects_boxes:
        errs.append("an equivariant relation needs transform.affects_boxes=true (use 'invariant' if boxes do not move)")
    if rel.type == "invariant" and t.affects_boxes:
        errs.append("an invariant relation needs transform.affects_boxes=false (use 'equivariant' if boxes move)")
    if not t.affects_boxes and rel.box_mapping != "identity":
        errs.append("box_mapping must be 'identity' when affects_boxes is false")
    if t.affects_boxes and rel.box_mapping == "identity":
        errs.append("box_mapping cannot be 'identity' when affects_boxes is true")
    if not is_supported(t.type):
        return errs
    try:
        out = apply_transform(t.type, _synthetic_image(), _param_variants(mr)[0])
    except Exception:  # noqa: BLE001 - reported by the executability check
        return errs
    if out.image.shape != _synthetic_image().shape:
        errs.append("the transform changes the image size, which the executor does not support")
    moves = not np.allclose(out.box_map(PROBE_BOX), PROBE_BOX)
    if moves and not t.affects_boxes:
        errs.append(f"{t.type} moves objects but affects_boxes is false")
    if not moves and t.affects_boxes:
        errs.append(f"{t.type} does not move objects but affects_boxes is true")
    return errs


def validate_mr(mr: MetamorphicRelation) -> QualityReport:
    return QualityReport(_check_syntax(mr), _check_executable(mr), _check_frame(mr))


def validate_raw(raw: dict) -> tuple[MetamorphicRelation | None, QualityReport]:
    """Validate a raw dict; schema failures are reported as syntax errors."""
    try:
        mr = MetamorphicRelation.model_validate(raw)
    except ValidationError as e:
        return None, QualityReport(syntax_errors=schema_error_messages(e))
    return mr, validate_mr(mr)


def to_validation_report(report: QualityReport, fix_iterations: int = 0) -> ValidationReport:
    return ValidationReport(
        syntax_ok=not report.syntax_errors,
        transform_executable=not report.executable_errors,
        frame_condition_ok=not report.frame_errors,
        fix_iterations=fix_iterations,
        errors=report.errors,
    )
