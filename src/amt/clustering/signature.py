"""MR signatures and pairwise similarity.

Follows the redundancy measure of Canizares et al.: a composite of Jaccard similarities over
different parts of the MR, with the semantic part (what the MR does) weighted most.
"""
from __future__ import annotations

import numpy as np

from amt.core.schemas import MetamorphicRelation

# group -> weight; weights sum to 1
WEIGHTS = {"core": 0.5, "classes": 0.2, "tags": 0.2, "context": 0.1}


def compute_signature(mr: MetamorphicRelation) -> list[str]:
    """Flat, sorted list of 'group:key:value' tokens."""
    tokens = {
        f"core:transform:{mr.transform.type}",
        f"core:relation:{mr.relation.type}",
        f"core:mapping:{mr.relation.box_mapping}",
    }
    classes = mr.relation.compare.restrict_to_classes
    if classes is None and isinstance(mr.applicability.target_classes, list):
        classes = mr.applicability.target_classes
    tokens |= {f"classes:class:{c}" for c in (classes or ["all"])}
    tokens |= {f"tags:tag:{t.lower()}" for t in mr.tags}
    tokens |= {f"context:cond:{c}" for c in mr.applicability.image_conditions}
    tokens |= {f"context:param:{k}" for k in (mr.transform.param_space or mr.transform.params)}
    return sorted(tokens)


def with_signature(mr: MetamorphicRelation) -> MetamorphicRelation:
    return mr.model_copy(update={"signature": compute_signature(mr)})


def _groups(signature: list[str]) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {g: set() for g in WEIGHTS}
    for tok in signature:
        groups[tok.split(":", 1)[0]].add(tok)
    return groups


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def similarity(a: list[str], b: list[str]) -> float:
    """Weighted Jaccard similarity in [0, 1]; 1.0 means identical signatures."""
    ga, gb = _groups(a), _groups(b)
    return sum(w * jaccard(ga[g], gb[g]) for g, w in WEIGHTS.items())


def similarity_matrix(mrs: list[MetamorphicRelation]) -> np.ndarray:
    sigs = [mr.signature or compute_signature(mr) for mr in mrs]
    n = len(sigs)
    m = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = similarity(sigs[i], sigs[j])
    return m
