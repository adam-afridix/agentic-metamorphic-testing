"""Which MRs may be offered to the bandit for a given image.

An MR is eligible when it is `validated`, the image satisfies its applicability conditions and,
if it targets specific classes, at least one of them was detected. Conditions are free text
written by people or by the LLM, so only the ones we can evaluate from the context are checked;
an unrecognised condition does not exclude the MR (it is reported by `unchecked_conditions`).
"""
from __future__ import annotations

from typing import Callable

from amt.core.schemas import MetamorphicRelation

from .context import BORDER_HIGH, BRIGHT_BRIGHTNESS, SMALL_DOMINATES, ContextFeatures

Predicate = Callable[[ContextFeatures], bool]

_LARGE: Predicate = lambda c: c.has_large_vehicles > 0  # noqa: E731
_DARK: Predicate = lambda c: c.is_dark  # noqa: E731
_BRIGHT: Predicate = lambda c: c.brightness >= BRIGHT_BRIGHTNESS  # noqa: E731
_DENSE: Predicate = lambda c: c.is_dense  # noqa: E731
_SMALL: Predicate = lambda c: c.small_object_frac >= SMALL_DOMINATES  # noqa: E731
_BORDER: Predicate = lambda c: c.border_density >= BORDER_HIGH  # noqa: E731

CONDITION_PREDICATES: dict[str, Predicate] = {
    "contains_large_vehicles": _LARGE,
    "large_vehicles": _LARGE,
    "night": _DARK,
    "dark": _DARK,
    "low_light": _DARK,
    "daytime": _BRIGHT,
    "bright": _BRIGHT,
    "high_density": _DENSE,
    "dense_scenes": _DENSE,
    "dense": _DENSE,
    "crowded": _DENSE,
    "small_objects": _SMALL,
    "border_objects": _BORDER,
    "objects_near_border": _BORDER,
}


def _evaluate(condition: str, ctx: ContextFeatures) -> bool | None:
    """True/False if the condition can be evaluated from the context, None if it cannot."""
    name = condition.strip().lower().replace("-", "_").replace(" ", "_")
    negate = False
    for prefix in ("no_", "not_"):
        if name.startswith(prefix) and name[len(prefix):] in CONDITION_PREDICATES:
            name, negate = name[len(prefix):], True
            break
    predicate = CONDITION_PREDICATES.get(name)
    if predicate is None:
        return None
    return predicate(ctx) != negate


def relevant_classes(mr: MetamorphicRelation) -> list[int] | None:
    """Classes the MR looks at (the executor restricts detections to the same set); None = all."""
    return mr.relation.compare.restrict_to_classes or (
        mr.applicability.target_classes if isinstance(mr.applicability.target_classes, list) else None
    )


def unchecked_conditions(mr: MetamorphicRelation, ctx: ContextFeatures) -> list[str]:
    return [c for c in mr.applicability.image_conditions if _evaluate(c, ctx) is None]


def ineligibility_reasons(mr: MetamorphicRelation, ctx: ContextFeatures) -> list[str]:
    reasons = []
    if mr.status != "validated":
        reasons.append(f"status is '{mr.status}', not 'validated'")
    for cond in mr.applicability.image_conditions:
        if _evaluate(cond, ctx) is False:
            reasons.append(f"image does not satisfy condition '{cond}'")
    classes = relevant_classes(mr)
    if classes is not None and not set(classes) & ctx.classes_present:
        reasons.append(f"none of the target classes {classes} was detected")
    return reasons


def is_eligible(mr: MetamorphicRelation, ctx: ContextFeatures) -> bool:
    return not ineligibility_reasons(mr, ctx)


def eligible_mrs(mrs: list[MetamorphicRelation], ctx: ContextFeatures) -> list[MetamorphicRelation]:
    return [m for m in mrs if is_eligible(m, ctx)]
