"""Retrieval over Qdrant in three modes, so their quality can be compared like for like.

* ``dense``          plain vector search (the baseline)
* ``hybrid``         dense + BM25, fused with reciprocal rank fusion inside Qdrant
* ``hybrid_rerank``  hybrid candidates re-scored by a cross-encoder

All models run locally through ONNX (fastembed), so retrieval needs no API key.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import lru_cache

from qdrant_client import QdrantClient, models

from supportdesk.config import Settings, get_settings

MODES = ("dense", "hybrid", "hybrid_rerank")
DENSE = "dense"
SPARSE = "bm25"


@dataclass
class Hit:
    page_path: str
    page_title: str
    product: str
    section: str
    url: str
    text: str
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def make_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, timeout=30)
    return QdrantClient(path=settings.qdrant_path)


class Retriever:
    def __init__(self, settings: Settings | None = None, client: QdrantClient | None = None):
        self.settings = settings or get_settings()
        self.client = client or make_client(self.settings)
        self._lock = threading.Lock()
        self._dense = None
        self._sparse = None
        self._reranker = None

    # --- models are loaded lazily: the reranker is large and only one mode needs it ---
    @property
    def dense(self):
        with self._lock:
            if self._dense is None:
                from fastembed import TextEmbedding

                self._dense = TextEmbedding(
                    self.settings.embedding_model, cache_dir=self.settings.model_cache_dir
                )
            return self._dense

    @property
    def sparse(self):
        with self._lock:
            if self._sparse is None:
                from fastembed import SparseTextEmbedding

                self._sparse = SparseTextEmbedding(
                    self.settings.sparse_model, cache_dir=self.settings.model_cache_dir
                )
            return self._sparse

    @property
    def reranker(self):
        with self._lock:
            if self._reranker is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._reranker = TextCrossEncoder(
                    self.settings.reranker_model, cache_dir=self.settings.model_cache_dir
                )
            return self._reranker

    def warm_up(self, mode: str | None = None) -> None:
        """Load the models for a mode up front so the first query is not slow."""
        mode = mode or self.settings.retrieval_mode
        _ = self.dense
        if mode != "dense":
            _ = self.sparse
        if mode == "hybrid_rerank":
            _ = self.reranker

    # --- embedding helpers, shared with the indexer ---
    def embed_dense(self, texts: Iterable[str]) -> list[list[float]]:
        return [v.tolist() for v in self.dense.embed(list(texts), batch_size=32)]

    def embed_sparse(self, texts: Iterable[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self.sparse.embed(list(texts), batch_size=64)
        ]

    def _query_dense(self, query: str) -> list[float]:
        return next(iter(self.dense.query_embed(query))).tolist()

    def _query_sparse(self, query: str) -> models.SparseVector:
        e = next(iter(self.sparse.query_embed(query)))
        return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())

    def search(
        self,
        query: str,
        mode: str | None = None,
        top_k: int | None = None,
        product: str | None = None,
    ) -> list[Hit]:
        mode = mode or self.settings.retrieval_mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        top_k = top_k or self.settings.top_k
        candidate_k = max(self.settings.candidate_k, top_k)

        query_filter = None
        if product:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source", match=models.MatchValue(value=product.lower())
                    )
                ]
            )

        if mode == "dense":
            response = self.client.query_points(
                self.settings.collection,
                query=self._query_dense(query),
                using=DENSE,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )
        else:
            response = self.client.query_points(
                self.settings.collection,
                prefetch=[
                    models.Prefetch(
                        query=self._query_dense(query),
                        using=DENSE,
                        limit=candidate_k,
                        filter=query_filter,
                    ),
                    models.Prefetch(
                        query=self._query_sparse(query),
                        using=SPARSE,
                        limit=candidate_k,
                        filter=query_filter,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=candidate_k if mode == "hybrid_rerank" else top_k,
                with_payload=True,
            )

        hits = [
            Hit(
                page_path=p.payload["page_path"],
                page_title=p.payload["page_title"],
                product=p.payload["product"],
                section=p.payload["section"],
                url=p.payload["url"],
                text=p.payload["text"],
                score=float(p.score),
            )
            for p in response.points
        ]

        if mode == "hybrid_rerank" and hits:
            documents = [f"{h.page_title} > {h.section}\n{h.text}" for h in hits]
            logits = list(self.reranker.rerank(query, documents))
            for hit, logit in zip(hits, logits, strict=True):
                hit.score = 1.0 / (1.0 + math.exp(-float(logit)))  # 0..1 relevance
            hits.sort(key=lambda h: h.score, reverse=True)
            hits = hits[:top_k]
        return hits


@lru_cache
def get_retriever() -> Retriever:
    return Retriever()
