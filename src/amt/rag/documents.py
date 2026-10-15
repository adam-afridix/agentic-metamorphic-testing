"""Turn the VisDrone knowledge and the MR knowledge base into short retrievable documents.

One document per fact, concern, class group and MR, so a retrieved hit is a self-contained
snippet that can go straight into an LLM prompt.
"""
from __future__ import annotations

from dataclasses import dataclass

from amt.core.schemas import MetamorphicRelation

KINDS = ("fact", "concern", "class_group", "mr")


@dataclass(frozen=True)
class Document:
    doc_id: str
    kind: str
    text: str
    mr_id: str | None = None


def knowledge_documents(knowledge: dict) -> list[Document]:
    names = knowledge["classes"]
    docs = [Document(f"fact-{i}", "fact", fact) for i, fact in enumerate(knowledge["scene_facts"])]
    docs += [
        Document(f"concern-{i}", "concern", f"Robustness concern: {c}.")
        for i, c in enumerate(knowledge.get("robustness_concerns", []))
    ]
    for group, ids in knowledge["class_groups"].items():
        members = ", ".join(names[str(i)] for i in ids)
        docs.append(Document(f"group-{group}", "class_group", f"{group.replace('_', ' ')}: {members}."))
    return docs


def _param_text(mr: MetamorphicRelation) -> str:
    space = mr.transform.param_space
    if space:
        return ", ".join(f"{k} in {v}" for k, v in space.items())
    return ", ".join(f"{k}={v}" for k, v in mr.transform.params.items()) or "no parameters"


def mr_document(mr: MetamorphicRelation) -> Document:
    conditions = ", ".join(mr.applicability.image_conditions) or "any image"
    classes = mr.applicability.target_classes
    text = (
        f"{mr.name.replace('_', ' ')}: {mr.description} "
        f"Transform {mr.transform.type} ({_param_text(mr)}), {mr.relation.type} relation. "
        f"Why for drone images: {mr.visdrone_rationale} "
        f"Applies to: {conditions}; classes: {classes}. Tags: {', '.join(mr.tags)}."
    )
    return Document(f"mr-{mr.mr_id}", "mr", text, mr_id=mr.mr_id)


def build_documents(knowledge: dict, mrs: list[MetamorphicRelation]) -> list[Document]:
    return knowledge_documents(knowledge) + [mr_document(m) for m in mrs]
