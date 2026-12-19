"""Compatibility entry point for sc_rag.retrieval.dense."""

from sc_rag.retrieval.dense import DenseIndex, build_dense_artifacts, chunks_sha256, main, read_chunks
from sc_rag.retrieval.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
    passage_text,
)

if __name__ == "__main__":
    main()
