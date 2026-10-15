"""Text embedders for the RAG index.

`SentenceEmbedder` wraps a sentence-transformers model. `HashingEmbedder` is a dependency-free
bag-of-words stand-in with deterministic output, used in tests and as an offline fallback.
Both return L2-normalised float32 rows, so inner product equals cosine similarity.
"""
from __future__ import annotations

import os
import re
import zlib
from typing import Protocol

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


class SentenceEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "auto"):
        # transformers tries to import TensorFlow/Flax when they are installed; we never use them.
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        from sentence_transformers import SentenceTransformer  # lazy: keeps stub-based tests light

        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    @classmethod
    def from_config(cls, config: dict) -> "SentenceEmbedder":
        return cls(config["rag"]["embedding_model"], config["detector"]["device"].split(":")[0])

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for word in _WORD.findall(text.lower()):
                h = zlib.crc32(word.encode("utf-8"))  # stable across processes, unlike hash()
                out[row, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return _normalise(out)
