"""Qwen picks the next MR from a shortlist, grounded by RAG.

Division of labour:
  * the bandit narrows the eligible MRs to a shortlist (highest upper confidence bound, so both
    promising and under-explored MRs make it) and supplies what it has learned so far;
  * RAG retrieves the VisDrone knowledge that matches the image and scores how relevant each
    shortlisted MR is to it;
  * Qwen reads that evidence and chooses one MR with a short reason.
Anything the LLM gets wrong (server down, unparsable reply, an id outside the shortlist) falls back
to the bandit's top choice, so a run never stalls on the language model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from amt.bandit.context import ContextFeatures
from amt.bandit.linucb import ArmScore
from amt.core.schemas import MetamorphicRelation
from amt.generation.generator import extract_json
from amt.generation.llm_client import LLMError
from amt.rag.index import RagIndex

SYSTEM = (
    "You choose the next metamorphic relation (MR) to run when testing the YOLOv8 object detector on "
    "drone images. Pick the MR most likely to reveal a weakness for THIS image. A bandit has estimated how "
    "informative each MR has been so far; a high uncertainty means it has rarely been tried on similar "
    "images, which makes it worth exploring. Answer with one JSON object only: "
    '{"mr_id": "<id from the list>", "reason": "<one sentence>"}.'
)


@dataclass(frozen=True)
class Candidate:
    mr: MetamorphicRelation
    score: ArmScore
    rag_score: float | None = None


@dataclass
class Selection:
    mr_id: str
    source: Literal["llm", "fallback", "single"]
    reason: str = ""
    shortlist: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return {"mr_id": self.mr_id, "source": self.source, "reason": self.reason, "shortlist": self.shortlist, "error": self.error}


class MRSelector:
    def __init__(self, client, rag: RagIndex, shortlist_size: int = 4, knowledge_k: int = 4, temperature: float = 0.2):
        self.client, self.rag = client, rag
        self.shortlist_size, self.knowledge_k, self.temperature = shortlist_size, knowledge_k, temperature

    def shortlist(
        self, ctx: ContextFeatures, eligible: list[MetamorphicRelation], scores: dict[str, ArmScore]
    ) -> list[Candidate]:
        ranked = sorted(eligible, key=lambda m: -scores[m.mr_id].ucb)[: self.shortlist_size]
        rag = self.rag.score_documents(ctx.describe(), [f"mr-{m.mr_id}" for m in ranked])
        return [Candidate(m, scores[m.mr_id], rag.get(f"mr-{m.mr_id}")) for m in ranked]

    def build_messages(self, ctx: ContextFeatures, candidates: list[Candidate]) -> list[dict]:
        hits = self.rag.search(ctx.describe(), k=self.knowledge_k, kinds={"fact", "concern", "class_group"})
        knowledge = "\n".join(f"- {h.document.text}" for h in hits)
        lines = []
        for c in candidates:
            rag = f", relevance to this image {c.rag_score:.2f}" if c.rag_score is not None else ""
            lines.append(
                f"- {c.mr.mr_id} ({c.mr.name}): {c.mr.description} Transform: {c.mr.transform.type}. "
                f"Bandit: estimated reward {c.score.mean:.2f}, uncertainty {c.score.bonus:.2f}, "
                f"tried {c.score.pulls} times{rag}."
            )
        user = (
            f"Image: {ctx.describe()}\n\nRelevant VisDrone knowledge:\n{knowledge}\n\n"
            f"Candidate MRs:\n" + "\n".join(lines) + "\n\nChoose exactly one mr_id from the candidates."
        )
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    def select(
        self,
        ctx: ContextFeatures,
        eligible: list[MetamorphicRelation],
        scores: dict[str, ArmScore],
        seed: int | None = None,
    ) -> Selection:
        candidates = self.shortlist(ctx, eligible, scores)
        ids = [c.mr.mr_id for c in candidates]
        if len(candidates) == 1:
            return Selection(ids[0], "single", "only one eligible MR", ids)

        def fallback(error: str) -> Selection:
            return Selection(ids[0], "fallback", "bandit's highest-UCB MR", ids, error)

        try:
            reply = self.client.chat(
                self.build_messages(ctx, candidates), json_mode=True, temperature=self.temperature, seed=seed
            )
            payload = extract_json(reply)
        except (LLMError, ValueError) as e:
            return fallback(f"LLM unavailable or unparsable: {e}")
        chosen = payload.get("mr_id") if isinstance(payload, dict) else None
        if chosen not in ids:
            return fallback(f"LLM answered {chosen!r}, which is not in the shortlist {ids}")
        return Selection(chosen, "llm", str(payload.get("reason", "")).strip(), ids)
