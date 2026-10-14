"""MR clustering for the development phase.

Groups MRs by signature similarity, flags candidates that duplicate an existing MR, and reports
which clusters contain only generated MRs (new areas the knowledge base does not cover yet).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from amt.core.schemas import MetamorphicRelation

from .signature import similarity, similarity_matrix, compute_signature

DEFAULT_DISTANCE_THRESHOLD = 0.5  # clusters merge while average similarity stays >= 0.5; on the seed MRs this gives photometric / flips / affine / scale groups
DEFAULT_DUPLICATE_THRESHOLD = 0.90


@dataclass
class Redundancy:
    candidate_id: str
    duplicate_of: str
    similarity: float


@dataclass
class ClusteringResult:
    ids: list[str]
    labels: list[int]
    clusters: dict[int, list[str]]
    representatives: dict[int, str]
    novel_clusters: list[int]  # clusters with no predefined MR
    similarity: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 0)))

    def to_report(self) -> dict:
        return {
            "n_mrs": len(self.ids),
            "n_clusters": len(self.clusters),
            "clusters": {
                str(c): {
                    "members": members,
                    "representative": self.representatives[c],
                    "novel": c in self.novel_clusters,
                }
                for c, members in self.clusters.items()
            },
        }


def _medoid(indices: list[int], sim: np.ndarray) -> int:
    """Member with the highest total similarity to the others; ties go to the lowest index."""
    return max(indices, key=lambda i: (sim[i, indices].sum(), -i))


def cluster_mrs(
    mrs: list[MetamorphicRelation], distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD
) -> ClusteringResult:
    if not mrs:
        raise ValueError("nothing to cluster")
    ids = [m.mr_id for m in mrs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate mr_id among MRs to cluster")
    sim = similarity_matrix(mrs)
    if len(mrs) == 1:
        labels = np.array([0])
    else:
        labels = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=distance_threshold,
        ).fit_predict(1.0 - sim)

    # renumber by first appearance so output is stable
    order: dict[int, int] = {}
    for lab in labels:
        order.setdefault(int(lab), len(order))
    labels = [order[int(lab)] for lab in labels]

    clusters: dict[int, list[str]] = {}
    representatives: dict[int, str] = {}
    novel: list[int] = []
    for c in sorted(set(labels)):
        idx = [i for i, lab in enumerate(labels) if lab == c]
        clusters[c] = [ids[i] for i in idx]
        predefined = [i for i in idx if mrs[i].source == "predefined"]
        representatives[c] = ids[_medoid(predefined or idx, sim)]
        if not predefined:
            novel.append(c)
    return ClusteringResult(ids, labels, clusters, representatives, novel, sim)


def find_redundant(
    candidates: list[MetamorphicRelation],
    reference: list[MetamorphicRelation],
    threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
) -> list[Redundancy]:
    """Candidates whose signature is at least `threshold` similar to a reference MR, or to an
    earlier candidate (so only the first of a group of duplicates is kept)."""
    found: list[Redundancy] = []
    kept: list[MetamorphicRelation] = []
    for cand in candidates:
        sig = cand.signature or compute_signature(cand)
        best_id, best = None, 0.0
        for other in list(reference) + kept:
            s = similarity(sig, other.signature or compute_signature(other))
            if s > best:
                best_id, best = other.mr_id, s
        if best >= threshold:
            found.append(Redundancy(cand.mr_id, best_id, best))
        else:
            kept.append(cand)
    return found
