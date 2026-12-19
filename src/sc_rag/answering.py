"""Public answer service, retriever factories and command-line entry point."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Protocol, Sequence

from .retrieval.dense import DenseIndex
from .retrieval.embeddings import DEFAULT_EMBEDDING_MODEL, create_embedder
from .retrieval.hybrid import HybridRetriever
from .retrieval.rerank import Reranker
from .models import (
    AgentStep,
    AgentTrace,
    AnswerClaim,
    AnswerMode,
    AnswerResponse,
    AnswerStatus,
    Citation,
    EvidenceSufficiency,
    SearchHit,
    SearchResponse,
)
from .observability import traced
from .qa.context import AnswerRun
from .qa.finalize import finalize
from .qa.generation import generate
from .qa.retrieval import retrieve
from .retrieval.bm25 import BM25Index

# Compatibility facade: retain legacy imports and shared urllib/os/time patch targets.
from .chat_client import (
    ChatClient,
    OpenAICompatibleChatClient,
)
from .qa.evidence import (
    ContextBudget,
    Evidence,
    EvidenceSpan,
    EvidencePlan,
    select_evidence,
    extract_requested_aliases,
    plan_evidence,
    _split_contiguous_spans,
    split_evidence_spans,
)
from .qa.prompts import (
    SYSTEM_PROMPT,
    MODE_INSTRUCTIONS,
    infer_mode,
    build_user_prompt,
    build_repair_prompt,
)
from .qa.validation import (
    RawCitation,
    RawClaim,
    RawAnswer,
    validation_issue,
    parse_json_object,
    abstention,
)


class Retriever(Protocol):
    def search(self, query: str, limit: int = 8) -> SearchResponse: ...


class GroundedAnswerService:
    def __init__(
        self,
        retriever: Retriever,
        client: ChatClient,
        *,
        budget: ContextBudget = ContextBudget(),
        retrieval_k: int = 30,
        known_aliases: Sequence[str] = (),
        prompt_snapshot=None,
    ) -> None:
        self.corpus_tools = None
        self.prompt_snapshot = prompt_snapshot
        self.retriever = retriever
        self.client = client
        self.budget = budget
        self.retrieval_k = retrieval_k
        self.known_aliases = list(known_aliases)

    @traced("answer", inputs=("question", "mode"))
    def answer(
        self,
        question: str,
        mode: AnswerMode = AnswerMode.auto,
        *,
        on_step: Callable[[AgentStep], None] | None = None,
        on_delta=None,
        history=(),
    ) -> AnswerResponse:
        routing_steps: list[AgentStep] = []
        scope = None
        if self.corpus_tools is not None:
            from .qa.source_scope import resolve_scope
            from .tool_agent import answer_with_tools, extract_exhaustive_term, route_corpus_question

            scope = resolve_scope(question, self.corpus_tools)
            if (
                scope
                and not scope.restricted
                and (extract_exhaustive_term(question) or mode == AnswerMode.deep_search)
            ):
                scope = None
            if not scope:
                term, explore = route_corpus_question(self.client, question, mode, routing_steps, on_step)
                if term or explore:
                    return answer_with_tools(
                        self,
                        self.corpus_tools,
                        question,
                        mode,
                        on_step=on_step,
                        on_delta=on_delta,
                        history=history,
                        exhaustive_term=term,
                        initial_steps=routing_steps,
                    )
        if mode == AnswerMode.deep_search and not scope:
            raise ValueError("深度检索需要受管语料库")

        run = AnswerRun(
            self,
            question,
            mode,
            scope=scope,
            history=history,
            steps=routing_steps,
            on_step=on_step,
            on_delta=on_delta,
        )
        plan = retrieve(run)
        if isinstance(plan, AnswerResponse):
            return plan
        generated = generate(run, plan)
        if isinstance(generated, AnswerResponse):
            return generated
        return finalize(run, generated)


def load_known_aliases(chunks: Path = Path("artifacts/chunks.jsonl")) -> list[str]:
    aliases: list[str] = []
    seen: set[str] = set()
    with chunks.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            alias = str(json.loads(line)["alias"])
            if alias not in seen:
                aliases.append(alias)
                seen.add(alias)
    return aliases


def build_qdrant_hybrid_retriever(
    *,
    chunks: Path = Path("artifacts/chunks.jsonl"),
    qdrant_url: str,
    collection_name: str = "sc_rag_public_chunks",
    embedding_provider: str = "local",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    reranker: Reranker | None = None,
    rerank_k: int = 30,
) -> HybridRetriever:
    from qdrant_client import QdrantClient
    from .retrieval.qdrant_store import QdrantDenseIndex

    bm25 = BM25Index.from_jsonl(chunks)
    embedder = create_embedder(embedding_provider, embedding_model)
    client = QdrantClient(url=qdrant_url, api_key=os.getenv("SC_RAG_QDRANT_API_KEY") or None, timeout=10)
    try:
        dense = QdrantDenseIndex(bm25.chunks, embedder, client, collection_name)
    except Exception:
        client.close()
        raise
    retriever = HybridRetriever(
        bm25, dense, reranker=reranker, rerank_k=rerank_k, candidate_k=40, max_per_paper=2
    )
    retriever.name = "hybrid_rrf_qdrant_reranked" if reranker else "hybrid_rrf_qdrant"
    return retriever


def build_hybrid_retriever(
    *,
    chunks: Path = Path("artifacts/chunks.jsonl"),
    matrix: Path = Path("artifacts/dense/embeddings.npy"),
    metadata: Path = Path("artifacts/dense/metadata.json"),
    embedding_provider: str = "local",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    reranker: Reranker | None = None,
    rerank_k: int = 30,
) -> HybridRetriever:
    if qdrant_url := os.getenv("SC_RAG_QDRANT_URL", "").strip():
        return build_qdrant_hybrid_retriever(
            chunks=chunks,
            qdrant_url=qdrant_url,
            collection_name=os.getenv("SC_RAG_QDRANT_COLLECTION", "sc_rag_public_chunks"),
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker=reranker,
            rerank_k=rerank_k,
        )
    embedder = create_embedder(embedding_provider, embedding_model)
    dense = DenseIndex.from_artifacts(chunks, matrix, metadata, embedder)
    return HybridRetriever(
        BM25Index.from_jsonl(chunks),
        dense,
        reranker=reranker,
        rerank_k=rerank_k,
        candidate_k=40,
        max_per_paper=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer from retrieved SC evidence with verified citations")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=[mode.value for mode in AnswerMode], default=AnswerMode.auto.value)
    parser.add_argument("--embedding-provider", choices=("local", "api"), default="local")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()
    service = GroundedAnswerService(
        build_hybrid_retriever(
            embedding_provider=args.embedding_provider,
            embedding_model=args.embedding_model,
        ),
        OpenAICompatibleChatClient.from_env(),
        known_aliases=load_known_aliases(),
    )
    result = service.answer(args.question, AnswerMode(args.mode))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
