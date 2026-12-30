import math

import pytest
from qdrant_client import models

from hybrid_eval.dataset import EVAL_QUERIES
from hybrid_eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from hybrid_eval.run_eval import evaluate
from hybrid_eval.search import (
    COLLECTION_NAME,
    build_client,
    search_bm25,
    search_dense,
    search_dense_post_filter,
    search_hybrid,
)


def test_metrics_values() -> None:
    relevant = frozenset({2, 4})
    retrieved = [1, 2, 4]
    assert recall_at_k(retrieved, relevant, k=3) == 1.0
    assert recall_at_k(retrieved, relevant, k=2) == 0.5
    assert mrr_at_k(retrieved, relevant, k=3) == 0.5
    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(4)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert math.isclose(ndcg_at_k(retrieved, relevant, k=3), expected_dcg / expected_idcg)


def test_metrics_reject_non_positive_k() -> None:
    with pytest.raises(ValueError):
        recall_at_k([1], frozenset({1}), k=0)
    with pytest.raises(ValueError):
        mrr_at_k([1], frozenset({1}), k=0)
    with pytest.raises(ValueError):
        ndcg_at_k([1], frozenset({1}), k=-1)


def test_tenant_isolation_and_post_filter_under_returns() -> None:
    client = build_client()
    for q in EVAL_QUERIES:
        for ids in (
            search_dense(client, q, limit=3),
            search_bm25(client, q, limit=3),
            search_hybrid(client, q, models.Fusion.RRF, limit=3),
            search_hybrid(client, q, models.Fusion.DBSF, limit=3),
        ):
            assert all(doc_id < 100 for doc_id in ids), f"leaked cross-tenant doc in {q.name}"

    rows = {
        r["strategy"]: r
        for r in evaluate(
            client,
            {
                "post": search_dense_post_filter,
                "pre": search_dense,
                "rrf": lambda c, q, lim: search_hybrid(c, q, models.Fusion.RRF, limit=lim),
                "dbsf": lambda c, q, lim: search_hybrid(c, q, models.Fusion.DBSF, limit=lim),
            },
            k=3,
        )
    }
    assert rows["post"]["avg_returned"] < 3.0
    assert rows["pre"]["avg_returned"] == 3.0
    assert rows["rrf"]["recall"] >= rows["pre"]["recall"]
    assert rows["dbsf"]["recall"] >= rows["pre"]["recall"]


def test_is_empty_vs_is_null_semantics() -> None:
    client = build_client()
    empty_points, _ = client.scroll(
        COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[models.IsEmptyCondition(is_empty=models.PayloadField(key="tags"))]
        ),
        limit=50,
        with_payload=False,
    )
    null_points, _ = client.scroll(
        COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[models.IsNullCondition(is_null=models.PayloadField(key="tags"))]
        ),
        limit=50,
        with_payload=False,
    )
    # id=2 has [], id=3 has None, id=6 is missing "tags" entirely.
    assert sorted(int(p.id) for p in empty_points) == [2, 3, 6]
    assert sorted(int(p.id) for p in null_points) == [3]
