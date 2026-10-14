"""Prompt templates for MR inference and for fixing invalid MRs.

Following Canizares et al. (2025), the strongest prompt contains existing MRs as structural
templates plus the input features (here, the VisDrone knowledge). Both parts can be switched off
to reproduce their ablation (detailed / noMR / noIF / none).
"""
from __future__ import annotations

import json
import random

from amt.core.schemas import MetamorphicRelation
from amt.core.transforms import REGISTRY
from amt.knowledge.loaders import knowledge_summary

TEMPLATE_ID = "mr_infer_v1"
FIX_TEMPLATE_ID = "mr_fix_v1"

# Fields the LLM is asked to write. The pipeline fills in id, source, status, generator, validation.
LLM_FIELDS = {"name", "description", "transform", "relation", "applicability", "visdrone_rationale", "tags"}

SYSTEM = (
    "You are an expert in metamorphic testing of object detectors on drone (UAV) imagery. "
    "A metamorphic relation (MR) pairs an image transformation with an expected relation between "
    "the detector's outputs on the original and the transformed image. "
    "Answer with a single JSON object only, no commentary."
)

RELATION_RULES = """\
Relation types:
- "invariant": the transform does not move objects (affects_boxes=false, box_mapping="identity"); detections must stay the same. Uses compare.min_f1_agreement.
- "equivariant": the transform moves objects (affects_boxes=true); source detections mapped through the transform must match the follow-up detections. box_mapping is "mirror_x", "mirror_y" or "affine". Uses compare.min_f1_agreement.
- "subset_preserving": objects may legitimately disappear (e.g. shrinking); at least a fraction of the mapped source detections must still be found. Uses compare.min_recall_of_source.
Rules: use only the transform types listed, with their parameters; every value in param_space must keep the image semantically the same scene; class ids are VisDrone ids 1-10; thresholds are between 0.5 and 1.0."""

OUTPUT_SHAPE = """\
Return {"mrs": [ ... ]} where each MR has exactly these keys:
{"name": "snake_case_name", "description": "...", "transform": {"type": "...", "params": {...}, "param_space": {...} or null, "affects_boxes": true|false},
 "relation": {"type": "...", "box_mapping": "...", "compare": {"match_iou_threshold": 0.5, "class_must_match": true, "restrict_to_classes": [..] or null, "min_f1_agreement": 0.8 or null, "min_recall_of_source": 0.7 or null}, "violation_if": "..."},
 "applicability": {"image_conditions": [...], "target_classes": "all" or [ids]}, "visdrone_rationale": "...", "tags": [...]}"""


def render_transform_catalog() -> str:
    lines = []
    for name, (_, required) in REGISTRY.items():
        params = ", ".join(required) if required else "no parameters"
        lines.append(f"- {name} ({params})")
    return "Available transforms:\n" + "\n".join(lines)


def mr_for_prompt(mr: MetamorphicRelation) -> dict:
    """The LLM-facing view of an MR (no ids, status or bookkeeping)."""
    return mr.model_dump(include=LLM_FIELDS, exclude_none=True)


def select_examples(seed_mrs: list[MetamorphicRelation], n: int, seed: int = 0) -> list[MetamorphicRelation]:
    """Pick n seed MRs, spread over different transform types, deterministically."""
    rng = random.Random(seed)
    pool = list(seed_mrs)
    rng.shuffle(pool)
    chosen, used_types = [], set()
    for mr in pool:
        if mr.transform.type not in used_types:
            chosen.append(mr)
            used_types.add(mr.transform.type)
        if len(chosen) == n:
            return chosen
    for mr in pool:  # fewer distinct types than n
        if mr not in chosen:
            chosen.append(mr)
        if len(chosen) == n:
            break
    return chosen


def build_generation_messages(
    knowledge: dict,
    seed_mrs: list[MetamorphicRelation],
    n: int = 3,
    n_examples: int = 3,
    existing_names: list[str] | None = None,
    include_knowledge: bool = True,
    include_examples: bool = True,
    focus: str | None = None,
    seed: int = 0,
) -> list[dict]:
    parts = [f"Propose {n} NEW metamorphic relations for testing an object detector on drone imagery."]
    if include_knowledge:
        parts.append("Domain knowledge:\n" + knowledge_summary(knowledge))
        concerns = ", ".join(knowledge.get("robustness_concerns", []))
        if concerns:
            parts.append(f"Robustness concerns: {concerns}")
    parts.append(render_transform_catalog())
    parts.append(RELATION_RULES)
    if include_examples:
        examples = [mr_for_prompt(m) for m in select_examples(seed_mrs, n_examples, seed)]
        parts.append("Existing MRs (use them as structural templates, do not copy them):\n" + json.dumps(examples, indent=1))
    if existing_names:
        parts.append("Do not reuse these names or ideas: " + ", ".join(sorted(existing_names)))
    if focus:
        parts.append(f"Focus on: {focus}")
    parts.append(OUTPUT_SHAPE)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_fix_messages(raw_mr: dict, errors: list[str]) -> list[dict]:
    """Ask the LLM to repair one MR given the evaluator's error report."""
    problems = "\n".join(f"- {e}" for e in errors)
    body = (
        "This metamorphic relation failed validation.\n\n"
        f"MR:\n{json.dumps(raw_mr, indent=1)}\n\n"
        f"Problems:\n{problems}\n\n"
        f"{render_transform_catalog()}\n\n{RELATION_RULES}\n\n"
        "Return the corrected MR as one JSON object with the same keys (not wrapped in a list). "
        "Change only what is needed to fix the problems."
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": body},
    ]
