# qdrant-hybrid-eval

A self-contained, zero-Docker, zero-API-key benchmark built on local `qdrant-client` (`:memory:`) that compares:

- **Post-filtering vs. Pre-filtering** in a multi-tenant dataset
- **Dense-only (Cosine)** vs. **BM25-only** vs. **Hybrid RRF** vs. **Hybrid DBSF**
- **`is_empty` vs. `is_null`** payload filter semantics
- Ranking metrics: **`Recall@3`**, **`MRR@3`**, **`NDCG@3`**, and average results returned

> **Note:** This repo uses deterministic, hand-crafted 6D intent vectors (not a live neural embedding model) over 24 synthetic fintech support tickets across two tenants (`acme` and `globex`) so every failure mode is reproducible offline in under a second.

## Benchmark Results

Measured with `python -m hybrid_eval.run_eval` (10 queries: 3 paraphrase, 3 exact-ID, 4 hybrid; `k=3`):

| Strategy | Recall@3 | MRR@3 | NDCG@3 | Avg Returned |
|---|---:|---:|---:|---:|
| Dense (post-filter bug) | 0.700 | 0.700 | 0.700 | 2.20 |
| Dense (pre-filter) | 0.900 | 0.767 | 0.800 | 3.00 |
| BM25 (pre-filter) | 0.700 | 0.700 | 0.700 | 1.70 |
| Hybrid RRF | 1.000 | 0.900 | 0.926 | 3.00 |
| Hybrid DBSF | 1.000 | 0.950 | 0.963 | 3.00 |

### Key Takeaways
1. **Post-filtering breaks recall in multi-tenant RAG:** global top-3 hits included `globex` distractors, dropping `avg_returned` to `2.20` and `Recall@3` from `0.900` to `0.700`.
2. **Dense misses exact IDs; BM25 misses paraphrases:** each single retriever drops to `0.700–0.767` `MRR@3`.
3. **Hybrid fusion recovers both:** RRF (`0.900 MRR@3`) is simple and scale-invariant; DBSF (`0.950 MRR@3`) scored higher here because preserving raw score gaps broke ties in favor of stronger semantic/keyword matches.
4. **Filter nuance (`is_empty` vs. `is_null`):** a missing key matches `is_empty` (`[2, 3, 6]`), while `is_null` matches only explicit `null` (`[3]`).

## Architecture

```mermaid
flowchart TD
    Q["Query (vector + text + tenant)"] --> PF["Pre-filter: tenant == 'acme'"]
    PF --> B1["Branch 1: Dense Cosine"]
    PF --> B2["Branch 2: BM25 TextIndex"]
    B1 --> F["Fusion (RRF or DBSF)"]
    B2 --> F
    F --> M["Metrics: Recall@3, MRR@3, NDCG@3"]
```

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m hybrid_eval.run_eval
pytest -v
```

## Related Open-Source Work
Built while auditing and contributing to [`qdrant/qdrant-client`](https://github.com/qdrant/qdrant-client) (see my [GitHub profile](https://github.com/vikkired-14)).
