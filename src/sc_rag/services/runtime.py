"""Build and close retrievers and answer services for a pinned corpus version."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..answering import GroundedAnswerService, OpenAICompatibleChatClient, load_known_aliases
from ..repositories.indexes import snapshot_payload
from ..retrieval.rerank import configured_reranker
from ..retrieval.bm25 import BM25Index
from ..settings import Settings
from .visibility import EmptyRetriever, FilteredRetriever, filter_documents, load_managed_bm25


def _apply_snapshot(values, payload):
    endpoint_hash = payload.get("embedding_config", {}).get("embedding_endpoint_sha256")
    if endpoint_hash:
        actual_hash = hashlib.sha256(values.get("EMBED_BASE_URL", "").rstrip("/").encode()).hexdigest()
        if actual_hash != endpoint_hash:
            raise ValueError("Embedding endpoint changed; rebuild the corpus before querying this version")
    for key in ("SC_RAG_EMBEDDING_PROVIDER", "SC_RAG_EMBEDDING_MODEL", "EMBED_MODEL_NAME"):
        if key in payload.get("config_snapshot", {}):
            saved = payload["config_snapshot"][key]
            if saved:
                values[key] = saved
            else:
                values.pop(key, None)


def _embedder(values):
    from ..retrieval.embeddings import OpenAICompatibleEmbedder, SentenceTransformerEmbedder

    if values.get("SC_RAG_EMBEDDING_PROVIDER", "local") == "api":
        return OpenAICompatibleEmbedder(
            values.get("EMBED_BASE_URL", ""),
            values.get("EMBED_API_KEY", ""),
            values.get("EMBED_MODEL_NAME", ""),
        )
    return SentenceTransformerEmbedder(values.get("SC_RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"))


def _build_index(values, chunks, collection):
    from ..retrieval.dense import DenseIndex
    from ..retrieval.hybrid import HybridRetriever

    reranker = configured_reranker(values)
    rerank_k = int(values.get("SC_RAG_RERANK_K", "30"))
    if not 1 <= rerank_k <= 500:
        raise ValueError("SC_RAG_RERANK_K must be between 1 and 500")
    if values.get("SC_RAG_QDRANT_URL"):
        from qdrant_client import QdrantClient
        from ..retrieval.qdrant_store import QdrantDenseIndex

        bm25 = BM25Index.from_jsonl(chunks)
        client = QdrantClient(
            url=values["SC_RAG_QDRANT_URL"], api_key=values.get("SC_RAG_QDRANT_API_KEY") or None, timeout=10
        )
        try:
            dense = QdrantDenseIndex(bm25.chunks, _embedder(values), client, collection)
            retriever = HybridRetriever(
                bm25, dense, reranker=reranker, rerank_k=rerank_k, candidate_k=40, max_per_paper=2
            )
            retriever.name = "hybrid_rrf_qdrant_reranked" if reranker else "hybrid_rrf_qdrant"
        except Exception:
            client.close()
            raise
    elif Path(values.get("SC_RAG_DENSE_MATRIX", "artifacts/dense/embeddings.npy")).exists():
        dense = DenseIndex.from_artifacts(
            chunks,
            Path(values.get("SC_RAG_DENSE_MATRIX", "artifacts/dense/embeddings.npy")),
            Path(values.get("SC_RAG_DENSE_METADATA", "artifacts/dense/metadata.json")),
            _embedder(values),
        )
        retriever = HybridRetriever(
            BM25Index.from_jsonl(chunks),
            dense,
            reranker=reranker,
            rerank_k=rerank_k,
            candidate_k=40,
            max_per_paper=2,
        )
    else:
        if reranker is not None:
            raise ValueError("Configured reranking requires a hybrid index")
        retriever = BM25Index.from_jsonl(chunks)
    return retriever


def build_retriever(settings: Settings, index_version_id=None, excluded_paper_ids=()):
    values = dict(settings.values)
    if index_version_id is None and values.get("SC_RAG_MANAGED", "false").lower() == "true":
        return EmptyRetriever(), []
    chunks = Path(values.get("SC_RAG_INDEX", "artifacts/chunks.jsonl"))
    collection = values.get("SC_RAG_QDRANT_COLLECTION", "sc_rag_public_chunks")
    if index_version_id is not None:
        payload = snapshot_payload(settings.database_path, index_version_id)
        chunks = Path(payload["chunks_path"])
        collection = payload["collection"]
        _apply_snapshot(values, payload)
    if chunks.exists() and not chunks.read_text().strip():
        return EmptyRetriever(), []
    retriever = filter_documents(_build_index(values, chunks, collection), excluded_paper_ids)
    aliases = load_known_aliases(chunks)
    if excluded_paper_ids:
        from ..retrieval.dense import read_chunks

        aliases = list(
            dict.fromkeys(
                chunk.alias for chunk in read_chunks(chunks) if chunk.paper_id not in excluded_paper_ids
            )
        )
    return retriever, aliases


def build_answer_service(settings: Settings, index_version_id=None, excluded_paper_ids=()):
    retriever, aliases = build_retriever(settings, index_version_id, excluded_paper_ids)
    service = GroundedAnswerService(
        retriever, OpenAICompatibleChatClient.from_values(settings.values), known_aliases=aliases
    )
    if index_version_id is not None:
        from ..tools.corpus import CorpusTools

        service.corpus_tools = CorpusTools(
            settings, index_version_id, excluded_paper_ids, retriever=retriever
        )
    return service


def close_answer_service(service):
    close_retriever(service.retriever)


def close_retriever(retriever):
    client = getattr(getattr(retriever, "dense", None), "client", None)
    if client is not None:
        client.close()
