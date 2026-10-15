import json

import numpy as np

from amt.bandit.context import ContextFeatures
from amt.bandit.linucb import ArmScore, DisjointLinUCB
from amt.core.schemas import MetamorphicRelation
from amt.generation.llm_client import LLMError
from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge
from amt.rag.documents import build_documents
from amt.rag.embedder import HashingEmbedder
from amt.rag.index import RagIndex
from amt.selection.selector import MRSelector

KB = load_mr_knowledge_base()
RAG = RagIndex.build(build_documents(load_visdrone_knowledge(), KB), HashingEmbedder())
CTX = ContextFeatures(1.0, 0.8, 0.2, 0.0, 0.3, 0.15, 35, frozenset({4, 6}))


class Scripted:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []

    def chat(self, messages, json_mode=False, temperature=None, seed=None):
        self.calls.append({"messages": messages, "json_mode": json_mode, "temperature": temperature, "seed": seed})
        if self.error:
            raise self.error
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def scores_for(mrs, favourite=None):
    return {m.mr_id: ArmScore(0.5, 0.9 if m.mr_id == favourite else 0.1, 2) for m in mrs}


def test_shortlist_keeps_the_highest_ucb_mrs_with_rag_relevance():
    sel = MRSelector(Scripted(), RAG, shortlist_size=3)
    cands = sel.shortlist(CTX, KB, scores_for(KB, favourite="MR-PRE-008"))
    assert len(cands) == 3 and cands[0].mr.mr_id == "MR-PRE-008"
    assert all(c.rag_score is not None for c in cands)


def test_prompt_contains_context_knowledge_candidates_and_bandit_stats():
    sel = MRSelector(Scripted(), RAG, shortlist_size=3)
    cands = sel.shortlist(CTX, KB, scores_for(KB))
    msgs = sel.build_messages(CTX, cands)
    user = msgs[1]["content"]
    assert msgs[0]["role"] == "system" and "mr_id" in msgs[0]["content"]
    assert "dark low-light image" in user and "Relevant VisDrone knowledge" in user
    assert all(c.mr.mr_id in user for c in cands) and "uncertainty" in user and "tried 2 times" in user


def test_valid_llm_choice_is_used():
    client = Scripted({"mr_id": "MR-PRE-006", "reason": "dark image"})
    sel = MRSelector(client, RAG, shortlist_size=8)
    out = sel.select(CTX, KB, scores_for(KB), seed=11)
    assert (out.mr_id, out.source, out.reason) == ("MR-PRE-006", "llm", "dark image")
    assert client.calls[0]["json_mode"] is True and client.calls[0]["seed"] == 11


def test_choice_outside_the_shortlist_falls_back_to_the_bandit():
    out = MRSelector(Scripted({"mr_id": "MR-PRE-008"}), RAG, shortlist_size=2).select(CTX, KB, scores_for(KB, "MR-PRE-005"))
    assert out.source == "fallback" and out.mr_id == "MR-PRE-005" and "not in the shortlist" in out.error


def test_unparsable_reply_and_server_errors_fall_back():
    bandit_top = "MR-PRE-003"
    for client in (Scripted("I think flipping is nice"), Scripted(error=LLMError("down")), Scripted(["MR-PRE-001"])):
        out = MRSelector(client, RAG, shortlist_size=3).select(CTX, KB, scores_for(KB, bandit_top))
        assert out.source == "fallback" and out.mr_id == bandit_top and out.error


def test_single_candidate_skips_the_llm():
    client = Scripted()
    out = MRSelector(client, RAG).select(CTX, KB[:1], scores_for(KB[:1]))
    assert out.source == "single" and out.mr_id == KB[0].mr_id and client.calls == []


def test_works_with_real_linucb_scores():
    bandit = DisjointLinUCB(dim=5)
    scores = bandit.scores(CTX.vector(), [m.mr_id for m in KB])
    out = MRSelector(Scripted({"mr_id": "MR-PRE-007", "reason": "r"}), RAG, shortlist_size=8).select(CTX, KB, scores)
    assert out.mr_id == "MR-PRE-007" and len(out.shortlist) == len(KB)
