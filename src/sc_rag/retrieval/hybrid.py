"""Parallel BM25 and dense retrieval with rank fusion and optional reranking."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from ..models import SearchHit, SearchResponse
from ..observability import traced
from .bm25 import BM25Index
from .dense import DenseIndex
from .diversity import apply_paper_diversity, deduplicate, mmr_order
from .embeddings import DEFAULT_EMBEDDING_MODEL, create_embedder
from .fusion import reciprocal_rank_fusion
from .rerank import DEFAULT_RERANKER_MODEL, CrossEncoderReranker, Reranker


class DenseRetriever(Protocol):
    def search(
        self, query: str, limit: int = 8, *, paper_ids: frozenset[str] | None = None
    ) -> SearchResponse: ...


class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseRetriever,
        reranker: Reranker | None = None,
        candidate_k: int = 40,
        rerank_k: int = 30,
        rrf_k: int = 60,
        max_per_paper: int = 2,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rerank_k = rerank_k
        self.rrf_k = rrf_k
        self.max_per_paper = max_per_paper
        self.name = "hybrid_rrf_reranked" if reranker else "hybrid_rrf"

    @traced("retrieve", kind="retriever", inputs=("query", "limit"))
    def search(
        self, query: str, limit: int = 8, *, paper_ids: frozenset[str] | None = None
    ) -> SearchResponse:
        lexical, semantic = self._recall(query, paper_ids)
        fused = reciprocal_rank_fusion(lexical.hits, semantic.hits, self.rrf_k)
        ranked = self._rerank(query, deduplicate(fused))
        diverse = apply_paper_diversity(mmr_order(ranked), limit, self.max_per_paper)
        hits = [self.bm25.attach_parent(hit) for hit in diverse]
        return SearchResponse(query=query, expanded_query=lexical.expanded_query, hits=hits)

    def _recall(
        self,
        query: str,
        paper_ids: frozenset[str] | None,
    ) -> tuple[SearchResponse, SearchResponse]:
        filters = {"paper_ids": paper_ids} if paper_ids is not None else {}
        with ThreadPoolExecutor(max_workers=2) as executor:
            lexical = executor.submit(self.bm25.search, query, self.candidate_k, **filters)
            semantic = executor.submit(self.dense.search, query, self.candidate_k, **filters)
            return lexical.result(), semantic.result()

    def _rerank(self, query: str, fused: list[SearchHit]) -> list[SearchHit]:
        if not self.reranker:
            return fused
        candidates = fused[: self.rerank_k]
        passages = [f"{hit.title}. {hit.retrieval_text()}" for hit in candidates]
        scores = self.reranker.score(query, passages)
        if len(scores) != len(candidates):
            raise ValueError("Reranker score count does not match candidate count")
        for hit, score in zip(candidates, scores, strict=True):
            hit.reranker_score = round(score, 6)
            hit.score = hit.reranker_score
        return sorted(
            candidates,
            key=lambda hit: (-float(hit.reranker_score), -float(hit.rrf_score), hit.chunk_id),
        )

    def search_alias(self, query: str, alias: str, limit: int = 1) -> SearchResponse:
        """Provide an exact-paper fallback for the answer evidence planner."""
        return self.bm25.search_alias(query, alias, limit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid search over the SC corpus")
    parser.add_argument("query")
    parser.add_argument("--chunks", type=Path, default=Path("artifacts/chunks.jsonl"))
    parser.add_argument("--matrix", type=Path, default=Path("artifacts/dense/embeddings.npy"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/dense/metadata.json"))
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-provider", choices=("local", "api"), default="local")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--candidate-k", type=int, default=40)
    parser.add_argument("--rerank-k", type=int, default=30)
    parser.add_argument("--max-per-paper", type=int, default=2)
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    embedder = create_embedder(args.embedding_provider, args.embedding_model)
    dense = DenseIndex.from_artifacts(args.chunks, args.matrix, args.metadata, embedder)
    reranker = None if args.no_reranker else CrossEncoderReranker(args.reranker_model)
    retriever = HybridRetriever(
        BM25Index.from_jsonl(args.chunks),
        dense,
        reranker=reranker,
        candidate_k=args.candidate_k,
        rerank_k=args.rerank_k,
        max_per_paper=args.max_per_paper,
    )
    response = retriever.search(args.query, args.limit)
    print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
