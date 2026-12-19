"""Build a Qdrant collection, reusing vectors only for matching embedding configurations."""

import hashlib
from pathlib import Path

from qdrant_client import models

from ..retrieval.dense import read_chunks
from ..retrieval.embeddings import DEFAULT_EMBEDDING_MODEL, passage_text
from ..retrieval.qdrant_store import normalized_vectors, point_id


def embedding_config(settings, snapshot, embedder) -> dict:
    keys = ("SC_RAG_EMBEDDING_PROVIDER", "SC_RAG_EMBEDDING_MODEL", "EMBED_MODEL_NAME")
    config = {key: snapshot.get(key, "") for key in keys}
    values = settings.values
    fallback = values.get("SC_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    config["resolved_model"] = embedder.model_name if embedder else values.get("EMBED_MODEL_NAME", fallback)
    if values.get("SC_RAG_EMBEDDING_PROVIDER", "local") == "api":
        endpoint = values.get("EMBED_BASE_URL", "").rstrip("/")
        config["embedding_endpoint_sha256"] = hashlib.sha256(endpoint.encode()).hexdigest()
    return config


def _previous_vectors(client, previous, config) -> dict:
    if not previous or previous["payload"].get("embedding_config") != config:
        return {}
    old = previous["payload"]
    chunks = read_chunks(Path(old["chunks_path"]))
    cache = {}
    for start in range(0, len(chunks), 128):
        batch = chunks[start : start + 128]
        ids = [point_id(chunk.chunk_id) for chunk in batch]
        points = client.retrieve(old["collection"], ids=ids, with_vectors=True)
        vectors = {str(point.id): point.vector for point in points}
        for chunk, identity in zip(batch, ids, strict=True):
            if identity in vectors:
                cache[passage_text(chunk)] = vectors[identity]
    return cache


def build_collection(client, embedder, collection, chunks, expected, previous, config) -> None:
    cache = _previous_vectors(client, previous, config)
    passages = dict.fromkeys(passage_text(chunk) for chunk in chunks)
    missing = [text for text in passages if text not in cache]
    for start in range(0, len(missing), 64):
        batch = missing[start : start + 64]
        vectors = normalized_vectors(embedder.encode(batch), len(batch)).tolist()
        cache.update(zip(batch, vectors, strict=True))

    dimension = len(cache[passage_text(chunks[0])])
    client.create_collection(
        collection,
        vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        metadata={"sc_rag": expected},
    )
    for start in range(0, len(chunks), 64):
        points = [
            models.PointStruct(
                id=point_id(chunk.chunk_id),
                vector=cache[passage_text(chunk)],
                payload={
                    **chunk.model_dump(exclude={"text"}),
                    "source_checksum": expected["chunks_sha256"],
                },
            )
            for chunk in chunks[start : start + 64]
        ]
        client.upsert(collection, points, wait=True)
