"""FastAPI application assembly, local service providers and readiness probes."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from ..answering import (
    GroundedAnswerService,
    OpenAICompatibleChatClient,
    build_hybrid_retriever,
    build_qdrant_hybrid_retriever,
    load_known_aliases,
)
from ..literature_review import LiteratureReviewService
from ..observability import shutdown_observability
from ..repositories.indexes import active_version
from ..retrieval.bm25 import BM25Index
from ..retrieval.rerank import configured_reranker
from . import chat, corpus, documents, managed, prompts, sessions
from .chat import answer, answer_stream, literature_review, search


@asynccontextmanager
async def lifespan(app):
    from .managed import get_settings, get_database, managed_enabled

    get_settings().install_environment_defaults()
    if managed_enabled():
        await asyncio.to_thread(get_database)
    yield
    await asyncio.to_thread(shutdown_observability)


app = FastAPI(title="SC-RAG", version="0.1.0", lifespan=lifespan)
managed_router = managed.router
for module in (sessions, documents, prompts, corpus):
    managed_router.include_router(module.router)
app.include_router(managed_router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send browser users to the interactive API documentation."""
    return RedirectResponse(url="/docs")


@lru_cache(maxsize=1)
def get_index() -> BM25Index:
    path = Path(os.getenv("SC_RAG_INDEX", "artifacts/chunks.jsonl"))
    if not path.exists():
        raise FileNotFoundError(f"Index is missing: {path}. Run `sc-rag-ingest` first.")
    return BM25Index.from_jsonl(path)


@lru_cache(maxsize=1)
def get_answer_service() -> GroundedAnswerService:
    chunks = Path(os.getenv("SC_RAG_INDEX", "artifacts/chunks.jsonl"))
    matrix = Path(os.getenv("SC_RAG_DENSE_MATRIX", "artifacts/dense/embeddings.npy"))
    metadata = Path(os.getenv("SC_RAG_DENSE_METADATA", "artifacts/dense/metadata.json"))
    reranker = configured_reranker()
    rerank_k = int(os.getenv("SC_RAG_RERANK_K", "30"))
    if not 1 <= rerank_k <= 500:
        raise ValueError("SC_RAG_RERANK_K must be between 1 and 500")
    if qdrant_url := os.getenv("SC_RAG_QDRANT_URL", "").strip():
        retriever = build_qdrant_hybrid_retriever(
            chunks=chunks,
            qdrant_url=qdrant_url,
            collection_name=os.getenv("SC_RAG_QDRANT_COLLECTION", "sc_rag_public_chunks"),
            embedding_provider=os.getenv("SC_RAG_EMBEDDING_PROVIDER", "local"),
            embedding_model=os.getenv("SC_RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
            reranker=reranker,
            rerank_k=rerank_k,
        )
    elif matrix.exists() and metadata.exists():
        retriever = build_hybrid_retriever(
            chunks=chunks,
            matrix=matrix,
            metadata=metadata,
            embedding_provider=os.getenv("SC_RAG_EMBEDDING_PROVIDER", "local"),
            embedding_model=os.getenv("SC_RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
            reranker=reranker,
            rerank_k=rerank_k,
        )
    else:
        if reranker is not None:
            raise ValueError("Configured reranking requires a hybrid index; BM25 fallback is disabled")
        # A checked-in BM25 index keeps the API and Agent demo runnable when
        # optional embedding weights are unavailable (for example offline).
        retriever = get_index()
    return GroundedAnswerService(
        retriever,
        OpenAICompatibleChatClient.from_env(),
        known_aliases=load_known_aliases(chunks),
    )


@lru_cache(maxsize=1)
def get_literature_review_service() -> LiteratureReviewService:
    return LiteratureReviewService(get_index(), OpenAICompatibleChatClient.from_env())


def request_index():
    from .managed import managed_enabled, get_database
    from ..services.runtime import load_managed_bm25

    return load_managed_bm25(get_database()) if managed_enabled() else get_index()


@app.get("/health")
def health() -> dict[str, object]:
    try:
        index = request_index()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"status": "ok", "chunks": len(index.chunks), "retriever": "bm25"}


@app.get("/ready")
def ready() -> dict[str, object]:
    """Report whether the full hybrid answering service can be constructed."""
    from .managed import managed_enabled, get_database, get_settings

    managed = managed_enabled()
    service = None
    try:
        if managed:
            from ..services.runtime import build_answer_service

            active = active_version(get_database())
            service = build_answer_service(get_settings(), active)
        else:
            service = get_answer_service()
        if service.retriever.name.startswith("hybrid_rrf_qdrant"):
            service.retriever.dense.check_ready()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    finally:
        if managed and service is not None:
            from ..services.runtime import close_answer_service

            close_answer_service(service)
    retriever = "bm25_fallback" if isinstance(service.retriever, BM25Index) else service.retriever.name
    reranker = getattr(service.retriever, "reranker", None)
    return {
        "status": "ready",
        "model": service.client.model_name,
        "retriever": retriever,
        "reranker": reranker.model_name if reranker else None,
    }


app.include_router(chat.router)
