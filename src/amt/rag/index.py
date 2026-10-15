"""FAISS-backed retrieval over the knowledge documents."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge

from .documents import Document, build_documents
from .embedder import Embedder, SentenceEmbedder


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float  # cosine similarity


class RagIndex:
    """Exact inner-product index. The corpus is a few dozen snippets, so a flat index is enough."""

    def __init__(self, embedder: Embedder, documents: list[Document], vectors: np.ndarray):
        if len(documents) != len(vectors):
            raise ValueError("documents and vectors must have the same length")
        self.embedder = embedder
        self.documents = documents
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    @classmethod
    def build(cls, documents: list[Document], embedder: Embedder) -> "RagIndex":
        return cls(embedder, documents, embedder.encode([d.text for d in documents]))

    @classmethod
    def from_config(cls, config: dict, embedder: Embedder | None = None) -> "RagIndex":
        docs = build_documents(load_visdrone_knowledge(), load_mr_knowledge_base())
        return cls.build(docs, embedder or SentenceEmbedder.from_config(config))

    def search(self, query: str, k: int = 4, kinds: set[str] | None = None) -> list[Hit]:
        """Top-k documents for the query, optionally restricted to the given kinds."""
        if not self.documents:
            return []
        scores, ids = self.index.search(self.embedder.encode([query]), len(self.documents))
        hits = []
        for score, i in zip(scores[0], ids[0]):
            doc = self.documents[int(i)]
            if kinds is None or doc.kind in kinds:
                hits.append(Hit(doc, float(score)))
            if len(hits) == k:
                break
        return hits

    def score_documents(self, query: str, doc_ids: list[str]) -> dict[str, float]:
        """Cosine similarity of the query to specific documents (used to rank bandit candidates)."""
        wanted = set(doc_ids)
        hits = self.search(query, len(self.documents))
        return {h.document.doc_id: h.score for h in hits if h.document.doc_id in wanted}

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        meta = {"embedder": self.embedder.name, "documents": [asdict(x) for x in self.documents]}
        (d / "documents.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> "RagIndex":
        d = Path(directory)
        meta = json.loads((d / "documents.json").read_text(encoding="utf-8"))
        if meta["embedder"] != embedder.name:
            raise ValueError(f"index was built with '{meta['embedder']}', not '{embedder.name}'")
        docs = [Document(**x) for x in meta["documents"]]
        index = faiss.read_index(str(d / "index.faiss"))
        vectors = faiss.rev_swig_ptr(index.get_xb(), index.ntotal * index.d).reshape(index.ntotal, index.d).copy()
        return cls(embedder, docs, vectors)
