import numpy as np
import pytest

from amt.clustering.cluster import cluster_mrs, find_redundant
from amt.clustering.signature import WEIGHTS, compute_signature, jaccard, similarity, similarity_matrix, with_signature
from amt.knowledge.loaders import load_mr_knowledge_base

KB = load_mr_knowledge_base()
BY_ID = {m.mr_id: m for m in KB}


def variant(base_id, new_id, source="llm_generated", **changes):
    mr = BY_ID[base_id].model_copy(deep=True)
    mr.mr_id, mr.source, mr.name = new_id, source, new_id.lower().replace("-", "_")
    for k, v in changes.items():
        setattr(mr, k, v)
    return mr


def test_weights_sum_to_one_and_jaccard_edges():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    assert jaccard(set(), set()) == 1.0 and jaccard({"a"}, set()) == 0.0
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_signature_content_and_stability():
    sig = compute_signature(BY_ID["MR-PRE-007"])
    assert "core:transform:scale_and_pad" in sig and "core:relation:subset_preserving" in sig
    assert "classes:class:all" in sig and "tags:tag:altitude" in sig and "context:param:scale" in sig
    assert sig == compute_signature(BY_ID["MR-PRE-007"]) and sig == sorted(sig)
    assert with_signature(BY_ID["MR-PRE-007"]).signature == sig


def test_similarity_identity_symmetry_and_ordering():
    m = similarity_matrix(KB)
    assert np.allclose(np.diag(m), 1.0) and np.allclose(m, m.T) and (m >= 0).all() and (m <= 1).all()
    ids = [x.mr_id for x in KB]
    flip_h, flip_v = ids.index("MR-PRE-003"), ids.index("MR-PRE-004")
    blur, rotate = ids.index("MR-PRE-001"), ids.index("MR-PRE-005")
    assert m[flip_h, flip_v] > m[flip_h, blur] and m[flip_h, flip_v] > m[blur, rotate]


def test_class_scope_changes_similarity():
    a = BY_ID["MR-PRE-007"]
    b = variant("MR-PRE-007", "MR-GEN-0001")
    b.relation.compare.restrict_to_classes = [5, 6, 9]
    assert similarity(compute_signature(a), compute_signature(b)) < 1.0


def test_clustering_groups_similar_mrs_and_marks_representatives():
    res = cluster_mrs(KB)
    ids = res.ids
    label = dict(zip(ids, res.labels))
    assert label["MR-PRE-003"] == label["MR-PRE-004"]  # both flips
    assert label["MR-PRE-003"] != label["MR-PRE-001"]
    assert label["MR-PRE-001"] == label["MR-PRE-002"] == label["MR-PRE-006"]  # photometric
    assert label["MR-PRE-005"] == label["MR-PRE-008"]  # rotation and shear (affine)
    assert label["MR-PRE-007"] not in {label["MR-PRE-001"], label["MR-PRE-003"], label["MR-PRE-005"]}
    assert sorted(i for members in res.clusters.values() for i in members) == sorted(ids)
    for c, rep in res.representatives.items():
        assert rep in res.clusters[c]
    assert res.novel_clusters == []  # every seed MR is predefined


def test_generated_only_cluster_is_novel():
    novel = variant("MR-PRE-005", "MR-GEN-0001")
    novel.transform.type = "scale_and_pad"
    novel.relation.type = "invariant"
    novel.relation.box_mapping = "identity"
    novel.tags = ["quantum"]
    novel.applicability.image_conditions = ["night"]
    novel.transform.param_space = {"zzz": [1]}
    res = cluster_mrs(KB + [novel], distance_threshold=0.4)
    c = res.labels[res.ids.index("MR-GEN-0001")]
    assert c in res.novel_clusters
    assert res.clusters[c] == ["MR-GEN-0001"]


def test_representative_prefers_predefined():
    dup = variant("MR-PRE-003", "MR-GEN-0002")
    res = cluster_mrs([dup, BY_ID["MR-PRE-003"]], distance_threshold=0.1)
    assert len(res.clusters) == 1 and list(res.representatives.values()) == ["MR-PRE-003"]


def test_edge_cases():
    assert cluster_mrs([KB[0]]).labels == [0]
    with pytest.raises(ValueError):
        cluster_mrs([])
    with pytest.raises(ValueError):
        cluster_mrs([KB[0], KB[0]])


def test_find_redundant_against_reference_and_among_candidates():
    dup_of_kb = variant("MR-PRE-005", "MR-GEN-0001")  # same signature, different name
    fresh = variant("MR-PRE-006", "MR-GEN-0002")
    fresh.tags, fresh.applicability.image_conditions = ["night"], ["dark_scene"]
    fresh.transform.type, fresh.relation.type, fresh.relation.box_mapping = "grayscale", "invariant", "identity"
    fresh.transform.param_space = None
    fresh_dup = fresh.model_copy(deep=True)
    fresh_dup.mr_id = "MR-GEN-0003"
    out = find_redundant([dup_of_kb, fresh, fresh_dup], KB)
    assert [(r.candidate_id, r.duplicate_of) for r in out] == [
        ("MR-GEN-0001", "MR-PRE-005"),
        ("MR-GEN-0003", "MR-GEN-0002"),
    ]
    assert all(r.similarity >= 0.9 for r in out)


def test_report_is_json_friendly():
    import json

    json.dumps(cluster_mrs(KB).to_report())
