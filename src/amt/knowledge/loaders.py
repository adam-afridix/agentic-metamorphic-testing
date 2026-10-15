"""Load the fixed VisDrone knowledge and the MR knowledge base."""
from __future__ import annotations

import json
from pathlib import Path

from amt.core.config import load_config
from amt.core.schemas import MetamorphicRelation


def load_visdrone_knowledge(path: str | Path | None = None) -> dict:
    path = path or load_config()["paths"]["visdrone_knowledge"]
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_mr_knowledge_base(path: str | Path | None = None) -> list[MetamorphicRelation]:
    """Validate every entry against the MR schema and reject duplicate ids."""
    path = path or load_config()["paths"]["mr_knowledge_base"]
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    mrs = [MetamorphicRelation.model_validate(entry) for entry in raw]
    ids = [m.mr_id for m in mrs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate mr_id in MR knowledge base")
    return mrs


def knowledge_summary(knowledge: dict) -> str:
    """Compact text form of the VisDrone knowledge, for prompts and RAG documents."""
    classes = ", ".join(f"{k}={v}" for k, v in knowledge["classes"].items())
    groups = "; ".join(f"{k}: {v}" for k, v in knowledge["class_groups"].items())
    facts = "\n".join(f"- {f}" for f in knowledge["scene_facts"])
    return f"Domain: {knowledge['domain']}\nClasses: {classes}\nGroups: {groups}\nFacts:\n{facts}"
