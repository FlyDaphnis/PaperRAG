from __future__ import annotations

import argparse
import json
import os
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient

from sc_rag.retrieval.dense import read_chunks
from sc_rag.retrieval.embeddings import DEFAULT_EMBEDDING_MODEL, create_embedder
from sc_rag.retrieval.qdrant_store import index_chunks
from sc_rag.ingestion.validation import load_parents


def main() -> None:
    parser = argparse.ArgumentParser(description="Index canonical public chunks into Qdrant")
    parser.add_argument("--chunks", type=Path, default=Path("artifacts/chunks.jsonl"))
    parser.add_argument("--url", default=os.getenv("SC_RAG_QDRANT_URL") or "http://localhost:6333")
    parser.add_argument("--collection", default=os.getenv("SC_RAG_QDRANT_COLLECTION", "sc_rag_public_chunks"))
    parser.add_argument("--provider", choices=("local", "api"), default=os.getenv("SC_RAG_EMBEDDING_PROVIDER", "local"))
    parser.add_argument("--model", default=os.getenv("SC_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    chunks = read_chunks(args.chunks)
    load_parents(args.chunks.with_name("parents.jsonl"), chunks)
    embedder = create_embedder(args.provider, args.model)
    with closing(QdrantClient(url=args.url, api_key=os.getenv("SC_RAG_QDRANT_API_KEY") or None, timeout=60)) as client:
        result = index_chunks(chunks, embedder, client, args.collection, args.batch_size)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
