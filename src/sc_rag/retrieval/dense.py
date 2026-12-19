"""On-disk dense index artifacts and in-process vector search."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..models import Chunk, SearchHit, SearchResponse
from ..observability import observation, traced
from .embeddings import DEFAULT_EMBEDDING_MODEL, Embedder, create_embedder, passage_text


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as handle:
        return [Chunk.model_validate_json(line) for line in handle if line.strip()]


def chunks_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_dense_artifacts(
    chunks_path: Path,
    matrix_path: Path,
    metadata_path: Path,
    embedder: Embedder,
) -> dict[str, object]:
    chunks = read_chunks(chunks_path)
    vectors = embedder.encode([passage_text(chunk) for chunk in chunks], show_progress=True)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(f"Embedding shape {vectors.shape} does not match {len(chunks)} chunks")
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(matrix_path, vectors.astype(np.float32))
    metadata = {
        "model_name": embedder.model_name,
        "chunks_sha256": chunks_sha256(chunks_path),
        "chunk_ids": [chunk.chunk_id for chunk in chunks],
        "shape": list(vectors.shape),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


class DenseIndex:
    name = "dense_multilingual_e5"

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder) -> None:
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Dense matrix row count must match chunk count")
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.embedder = embedder

    @classmethod
    def from_artifacts(
        cls,
        chunks_path: Path,
        matrix_path: Path,
        metadata_path: Path,
        embedder: Embedder,
    ) -> "DenseIndex":
        chunks = read_chunks(chunks_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["model_name"] != embedder.model_name:
            raise ValueError("Embedding model differs from the model used to build the dense index")
        if metadata["chunks_sha256"] != chunks_sha256(chunks_path):
            raise ValueError("Chunks changed after the dense index was built; rebuild it")
        if metadata["chunk_ids"] != [chunk.chunk_id for chunk in chunks]:
            raise ValueError("Dense metadata chunk order does not match chunks")
        return cls(chunks, np.load(matrix_path), embedder)

    @traced("local_dense_retrieve", kind="retriever", inputs=("query", "limit"))
    def search(
        self, query: str, limit: int = 8, *, paper_ids: frozenset[str] | None = None
    ) -> SearchResponse:
        query_vector = self.embedder.encode([f"query: {query}"])[0]
        with observation("local_vector_search", metadata={"limit": limit}):
            scores = self.vectors @ query_vector
            eligible = (
                np.arange(len(self.chunks))
                if paper_ids is None
                else np.asarray([i for i, c in enumerate(self.chunks) if c.paper_id in paper_ids], dtype=int)
            )
            limit = min(limit, len(eligible))
            indices = (
                eligible[np.argpartition(-scores[eligible], limit - 1)[:limit]] if limit else eligible[:0]
            )
            indices = sorted(
                indices.tolist(), key=lambda index: (-float(scores[index]), self.chunks[index].chunk_id)
            )
        hits = [
            SearchHit(
                **self.chunks[index].model_dump(),
                score=round(float(scores[index]), 6),
                rank=rank,
                dense_rank=rank,
            )
            for rank, index in enumerate(indices, start=1)
        ]
        return SearchResponse(query=query, expanded_query=query, hits=hits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dense semantic search over the SC corpus")
    parser.add_argument("query")
    parser.add_argument("--chunks", type=Path, default=Path("artifacts/chunks.jsonl"))
    parser.add_argument("--matrix", type=Path, default=Path("artifacts/dense/embeddings.npy"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/dense/metadata.json"))
    parser.add_argument("--provider", choices=("local", "api"), default="local")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    embedder = create_embedder(args.provider, args.model)
    response = DenseIndex.from_artifacts(args.chunks, args.matrix, args.metadata, embedder).search(
        args.query, args.limit
    )
    print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
