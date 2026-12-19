from __future__ import annotations

import hashlib
import json
import uuid

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .embeddings import Embedder, passage_text
from ..models import Chunk, SearchHit, SearchResponse
from ..observability import observation, traced


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"sc-rag:{chunk_id}"))


def manifest(chunks: list[Chunk], embedder: Embedder) -> dict[str, object]:
    if not chunks or len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("Chunks must be nonempty and have unique IDs")
    records = [
        chunk.model_dump(exclude_none=True) for chunk in sorted(chunks, key=lambda chunk: chunk.chunk_id)
    ]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {
        "schema_version": 1,
        "chunks_sha256": digest,
        "model_name": embedder.model_name,
        "chunk_count": len(chunks),
        "passage_format": (
            "e5-title-structure-text-v2"
            if any(c.chunking_version == "parent-child-v3" for c in chunks)
            else "e5-title-text-v1"
        ),
    }


def normalized_vectors(values, count: int) -> np.ndarray:
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0:
        raise ValueError("Embedding shape does not match input")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(vectors)) or not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Embeddings must be finite nonzero vectors")
    return vectors / norms


def validate_collection(info, expected: dict[str, object], dimension: int | None = None) -> None:
    if (info.config.metadata or {}).get("sc_rag") != expected:
        raise ValueError("Qdrant corpus/model differs from local chunks; build a new collection")
    vectors = info.config.params.vectors
    if not isinstance(vectors, models.VectorParams) or vectors.distance != models.Distance.COSINE:
        raise ValueError("Qdrant requires one unnamed cosine vector")
    if dimension is not None and vectors.size != dimension:
        raise ValueError("Qdrant vector dimension mismatch")


def index_chunks(
    chunks: list[Chunk], embedder: Embedder, client: QdrantClient, collection_name: str, batch_size: int = 64
) -> dict[str, object]:
    expected = manifest(chunks, embedder)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    exists = client.collection_exists(collection_name)
    if exists:
        validate_collection(client.get_collection(collection_name), expected)
    dimension = None
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = normalized_vectors(embedder.encode([passage_text(chunk) for chunk in batch]), len(batch))
        if dimension is None:
            dimension = vectors.shape[1]
            if exists:
                validate_collection(client.get_collection(collection_name), expected, dimension)
            else:
                client.create_collection(
                    collection_name,
                    vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
                    metadata={"sc_rag": expected},
                )
        if vectors.shape[1] != dimension:
            raise ValueError("Embedding dimension changed between batches")
        points = [
            models.PointStruct(
                id=point_id(chunk.chunk_id),
                vector=vector.tolist(),
                payload={**chunk.model_dump(exclude={"text"}), "source_checksum": expected["chunks_sha256"]},
            )
            for chunk, vector in zip(batch, vectors, strict=True)
        ]
        client.upsert(collection_name, points, wait=True)
    return {"collection": collection_name, **expected, "vector_size": dimension}


class QdrantDenseIndex:
    name = "dense_qdrant"

    def __init__(self, chunks: list[Chunk], embedder: Embedder, client: QdrantClient, collection_name: str):
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.embedder = embedder
        self.client = client
        self.collection_name = collection_name
        self.expected = manifest(chunks, embedder)
        self.check_ready()

    def check_ready(self) -> None:
        try:
            info = self.client.get_collection(self.collection_name)
            validate_collection(info, self.expected)
            if self.client.count(self.collection_name, exact=True).count != len(self.chunks):
                raise ValueError("Qdrant index is incomplete; rerun the index command")
        except (ResponseHandlingException, UnexpectedResponse) as error:
            raise RuntimeError("Qdrant unavailable or collection missing; check service and index") from error

    @traced("dense_retrieve", kind="retriever", inputs=("query", "limit"))
    def search(
        self, query: str, limit: int = 8, *, paper_ids: frozenset[str] | None = None
    ) -> SearchResponse:
        if limit < 1:
            raise ValueError("limit must be positive")
        if paper_ids is not None and not paper_ids:
            return SearchResponse(query=query, expanded_query=query, hits=[])
        filters = {}
        if paper_ids is not None:
            filters["query_filter"] = models.Filter(
                must=[models.FieldCondition(key="paper_id", match=models.MatchAny(any=sorted(paper_ids)))]
            )
        self.check_ready()
        vector = normalized_vectors(self.embedder.encode([f"query: {query}"]), 1)[0]
        try:
            validate_collection(self.client.get_collection(self.collection_name), self.expected, len(vector))
            with observation(
                "qdrant_search", metadata={"collection": self.collection_name, "limit": limit}
            ) as span:
                points = self.client.query_points(
                    self.collection_name,
                    query=vector.tolist(),
                    limit=min(limit, len(self.chunks)),
                    with_payload=True,
                    **filters,
                ).points
                span.update(metadata={"count": len(points)})
        except (ResponseHandlingException, UnexpectedResponse) as error:
            raise RuntimeError("Qdrant query failed") from error
        hits = []
        for point in points:
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")
            if not isinstance(chunk_id, str) or chunk_id not in self.chunks:
                raise ValueError("Qdrant returned an unknown chunk_id")
            if paper_ids is not None and self.chunks[chunk_id].paper_id not in paper_ids:
                raise ValueError("Qdrant hit outside requested paper set")
            if (
                str(point.id) != point_id(chunk_id)
                or payload.get("source_checksum") != self.expected["chunks_sha256"]
            ):
                raise ValueError("Qdrant point does not match canonical chunks")
            hits.append(SearchHit(**self.chunks[chunk_id].model_dump(), score=point.score, rank=1))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        for rank, hit in enumerate(hits, 1):
            hit.rank = rank
            hit.dense_rank = rank
        return SearchResponse(query=query, expanded_query=query, hits=hits)
