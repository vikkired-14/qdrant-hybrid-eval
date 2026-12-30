"""Local Qdrant (:memory:) search strategies: Dense, BM25, RRF, DBSF, and Post- vs Pre-filtering."""

from qdrant_client import QdrantClient, models

from hybrid_eval.dataset import TICKETS, EvalQuery, Ticket

COLLECTION_NAME = "support_tickets"
VECTOR_NAME = "semantic"
TEXT_FIELD = "text"


def build_client(tickets: list[Ticket] = TICKETS) -> QdrantClient:
    client = QdrantClient(":memory:")
    vector_size = len(tickets[0].vector)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            VECTOR_NAME: models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        },
    )
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name=TEXT_FIELD,
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            scoring=True,
        ),
    )
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=t.id,
                vector={VECTOR_NAME: t.vector},
                payload={"tenant": t.tenant, TEXT_FIELD: t.text, **t.payload_extra},
            )
            for t in tickets
        ],
    )
    return client


def _tenant_filter(tenant: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="tenant", match=models.MatchValue(value=tenant))]
    )


def search_dense(client: QdrantClient, query: EvalQuery, limit: int = 3) -> list[int]:
    res = client.query_points(
        COLLECTION_NAME,
        query=query.query_vector,
        using=VECTOR_NAME,
        query_filter=_tenant_filter(query.tenant),
        limit=limit,
        with_payload=False,
    )
    return [int(p.id) for p in res.points]


def search_dense_post_filter(client: QdrantClient, query: EvalQuery, limit: int = 3) -> list[int]:
    """Deliberately flawed post-filter: takes global top-k first, then filters by tenant."""
    res = client.query_points(
        COLLECTION_NAME,
        query=query.query_vector,
        using=VECTOR_NAME,
        limit=limit,
        with_payload=["tenant"],
    )
    return [
        int(p.id)
        for p in res.points
        if p.payload is not None and p.payload.get("tenant") == query.tenant
    ]


def search_bm25(client: QdrantClient, query: EvalQuery, limit: int = 3) -> list[int]:
    res = client.query_points(
        COLLECTION_NAME,
        query=models.TextQuery(text=models.TextQueryInput(query=query.query_text)),
        using=TEXT_FIELD,
        query_filter=_tenant_filter(query.tenant),
        limit=limit,
        with_payload=False,
    )
    return [int(p.id) for p in res.points]


def search_hybrid(
    client: QdrantClient,
    query: EvalQuery,
    fusion: models.Fusion,
    limit: int = 3,
    prefetch_limit: int = 10,
) -> list[int]:
    flt = _tenant_filter(query.tenant)
    res = client.query_points(
        COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=query.query_vector, using=VECTOR_NAME, filter=flt, limit=prefetch_limit
            ),
            models.Prefetch(
                query=models.TextQuery(text=models.TextQueryInput(query=query.query_text)),
                using=TEXT_FIELD,
                filter=flt,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=fusion),
        limit=limit,
        with_payload=False,
    )
    return [int(p.id) for p in res.points]
