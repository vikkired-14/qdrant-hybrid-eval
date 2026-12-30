"""CLI benchmark comparing retrieval strategies on the local synthetic ticket dataset."""

from collections.abc import Callable

from qdrant_client import QdrantClient, models

from hybrid_eval.dataset import EVAL_QUERIES, EvalQuery
from hybrid_eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from hybrid_eval.search import (
    build_client,
    search_bm25,
    search_dense,
    search_dense_post_filter,
    search_hybrid,
)

StrategyFn = Callable[[QdrantClient, EvalQuery, int], list[int]]


def evaluate(
    client: QdrantClient,
    strategies: dict[str, StrategyFn],
    queries: list[EvalQuery] = EVAL_QUERIES,
    k: int = 3,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for name, fn in strategies.items():
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        avg_returned: list[int] = []
        for q in queries:
            ids = fn(client, q, k)
            recalls.append(recall_at_k(ids, q.relevant_ids, k))
            mrrs.append(mrr_at_k(ids, q.relevant_ids, k))
            ndcgs.append(ndcg_at_k(ids, q.relevant_ids, k))
            avg_returned.append(len(ids))
        n = len(queries)
        rows.append(
            {
                "strategy": name,
                "recall": sum(recalls) / n,
                "mrr": sum(mrrs) / n,
                "ndcg": sum(ndcgs) / n,
                "avg_returned": sum(avg_returned) / n,
            }
        )
    return rows


def main() -> None:
    client = build_client()
    k = 3
    strategies: dict[str, StrategyFn] = {
        "Dense (post-filter bug)": search_dense_post_filter,
        "Dense (pre-filter)": search_dense,
        "BM25 (pre-filter)": search_bm25,
        "Hybrid RRF": lambda c, q, lim: search_hybrid(c, q, models.Fusion.RRF, limit=lim),
        "Hybrid DBSF": lambda c, q, lim: search_hybrid(c, q, models.Fusion.DBSF, limit=lim),
    }
    rows = evaluate(client, strategies, k=k)
    print(f"| Strategy | Recall@{k} | MRR@{k} | NDCG@{k} | Avg Returned |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['strategy']} | {r['recall']:.3f} | {r['mrr']:.3f} "
            f"| {r['ndcg']:.3f} | {r['avg_returned']:.2f} |"
        )


if __name__ == "__main__":
    main()
