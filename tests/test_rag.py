import pytest

from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge
from amt.rag.documents import build_documents, mr_document
from amt.rag.embedder import HashingEmbedder
from amt.rag.index import RagIndex

KNOWLEDGE = load_visdrone_knowledge()
KB = load_mr_knowledge_base()
EMB = HashingEmbedder()


def test_documents_cover_knowledge_and_every_mr():
    docs = build_documents(KNOWLEDGE, KB)
    kinds = [d.kind for d in docs]
    assert kinds.count("fact") == len(KNOWLEDGE["scene_facts"])
    assert kinds.count("concern") == len(KNOWLEDGE["robustness_concerns"])
    assert kinds.count("class_group") == len(KNOWLEDGE["class_groups"])
    assert {d.mr_id for d in docs if d.kind == "mr"} == {m.mr_id for m in KB}
    assert len({d.doc_id for d in docs}) == len(docs)


def test_mr_document_mentions_transform_and_parameters():
    doc = mr_document(KB[6])  # MR-PRE-007 altitude scale
    assert "scale_and_pad" in doc.text and "0.5" in doc.text and "altitude" in doc.text


def test_hashing_embedder_is_deterministic_and_normalised():
    a, b = EMB.encode(["night scene with trucks"]), EMB.encode(["night scene with trucks"])
    assert (a == b).all()
    assert abs(float((a * a).sum()) - 1.0) < 1e-5


def test_search_ranks_the_matching_document_first():
    index = RagIndex.build(build_documents(KNOWLEDGE, KB), EMB)
    hits = index.search("blur and sensor noise", k=3)
    assert hits[0].document.kind in {"concern", "mr"}
    assert "blur" in hits[0].document.text.lower()
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_search_can_restrict_to_kinds():
    index = RagIndex.build(build_documents(KNOWLEDGE, KB), EMB)
    hits = index.search("rotation of the camera", k=5, kinds={"mr"})
    assert len(hits) == 5 and all(h.document.kind == "mr" for h in hits)


def test_score_documents_returns_requested_ids_only():
    index = RagIndex.build(build_documents(KNOWLEDGE, KB), EMB)
    scores = index.score_documents("flip the image", ["mr-MR-PRE-003", "mr-MR-PRE-004", "nope"])
    assert set(scores) == {"mr-MR-PRE-003", "mr-MR-PRE-004"}


def test_save_and_load_round_trip(tmp_path):
    index = RagIndex.build(build_documents(KNOWLEDGE, KB), EMB)
    index.save(tmp_path)
    loaded = RagIndex.load(tmp_path, EMB)
    q = "objects near the image border"
    assert [(h.document.doc_id, round(h.score, 5)) for h in loaded.search(q)] == [
        (h.document.doc_id, round(h.score, 5)) for h in index.search(q)
    ]


def test_load_rejects_index_built_with_another_embedder(tmp_path):
    RagIndex.build(build_documents(KNOWLEDGE, KB), EMB).save(tmp_path)
    with pytest.raises(ValueError):
        RagIndex.load(tmp_path, HashingEmbedder(dim=128))


@pytest.mark.slow
def test_sentence_embedder_retrieves_semantically_related_snippets():
    from amt.core.config import load_config
    from amt.rag.embedder import SentenceEmbedder

    index = RagIndex.build(build_documents(KNOWLEDGE, KB), SentenceEmbedder.from_config(load_config()))
    top = index.search("photo taken at dusk with little light", k=3)
    assert any("light" in h.document.text.lower() or "bright" in h.document.text.lower() for h in top)
