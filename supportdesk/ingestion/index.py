"""Embed chunks (dense + BM25) and upsert them into a Qdrant collection."""

from __future__ import annotations

import time

from qdrant_client import models

from supportdesk.ingestion.parse import Chunk
from supportdesk.retrieval.engine import DENSE, SPARSE, Retriever

BATCH = 128


def build_index(chunks: list[Chunk], retriever: Retriever, log=print) -> None:
    client = retriever.client
    name = retriever.settings.collection

    dim = len(retriever.embed_dense(["dimension probe"])[0])
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # IDF is computed by Qdrant at query time, which is what makes this BM25.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )

    started = time.perf_counter()
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start : start + BATCH]
        texts = [c.embed_text for c in batch]
        dense = retriever.embed_dense(texts)
        sparse = retriever.embed_sparse(texts)
        client.upsert(
            name,
            points=[
                models.PointStruct(
                    id=chunk.id,
                    vector={DENSE: d, SPARSE: s},
                    payload=chunk.to_dict(),
                )
                for chunk, d, s in zip(batch, dense, sparse, strict=True)
            ],
        )
        done = min(start + BATCH, len(chunks))
        log(f"  indexed {done}/{len(chunks)} chunks ({time.perf_counter() - started:.0f}s)")

    if retriever.settings.qdrant_url:
        client.create_payload_index(name, "source", models.PayloadSchemaType.KEYWORD)
