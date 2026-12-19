#!/usr/bin/env python3
"""Run Phase 1 retrieval ablations with shared model instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_retrieval import evaluate
from sc_rag.retrieval.dense import DenseIndex
from sc_rag.retrieval.embeddings import DEFAULT_EMBEDDING_MODEL, create_embedder
from sc_rag.retrieval.hybrid import HybridRetriever
from sc_rag.retrieval.rerank import DEFAULT_RERANKER_MODEL, CrossEncoderReranker
from sc_rag.retrieval.bm25 import BM25Index
from sc_rag.answering import build_qdrant_hybrid_retriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=Path("artifacts/chunks.jsonl"))
    parser.add_argument("--matrix", type=Path, default=Path("artifacts/dense/embeddings.npy"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/dense/metadata.json"))
    parser.add_argument("--questions", type=Path, default=Path("data/eval/questions.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/eval/gold_answers.jsonl"))
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-provider", choices=("local", "api"), default="local")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--candidate-k", type=int, default=40)
    parser.add_argument("--rerank-k", type=int, default=30)
    parser.add_argument("--max-per-paper", type=int, default=2)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("bm25", "dense", "hybrid", "reranker", "qdrant_hybrid"),
        default=("bm25", "dense", "hybrid", "reranker"),
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase1_eval.json"))
    parser.add_argument("--qdrant-url")
    parser.add_argument("--qdrant-collection")
    return parser


def build_retrievers(args: argparse.Namespace) -> dict:
    if "qdrant_hybrid" in args.stages and (not args.qdrant_url or not args.qdrant_collection):
        raise ValueError("qdrant_hybrid requires --qdrant-url and --qdrant-collection")
    bm25 = BM25Index.from_jsonl(args.chunks)
    retrievers = {"bm25": bm25}
    if set(args.stages) & {"dense", "hybrid", "reranker"}:
        embedder = create_embedder(args.embedding_provider, args.embedding_model)
        dense = DenseIndex.from_artifacts(args.chunks, args.matrix, args.metadata, embedder)
        retrievers["dense"] = dense
        retrievers["hybrid"] = HybridRetriever(bm25, dense, candidate_k=args.candidate_k,
                                                max_per_paper=args.max_per_paper)
    if "qdrant_hybrid" in args.stages:
        retriever = build_qdrant_hybrid_retriever(
            chunks=args.chunks, qdrant_url=args.qdrant_url, collection_name=args.qdrant_collection,
            embedding_provider=args.embedding_provider, embedding_model=args.embedding_model)
        retriever.candidate_k = args.candidate_k
        retriever.max_per_paper = args.max_per_paper
        retrievers["qdrant_hybrid"] = retriever
    if "reranker" in args.stages:
        print("loading cross-encoder reranker...", flush=True)
        retrievers["reranker"] = HybridRetriever(
            bm25,
            dense,
            reranker=CrossEncoderReranker(args.reranker_model),
            candidate_k=args.candidate_k,
            rerank_k=args.rerank_k,
            max_per_paper=args.max_per_paper,
        )

    return retrievers


def main() -> None:
    args = build_parser().parse_args()
    retrievers = build_retrievers(args)
    reports = []
    for stage in args.stages:
        print(f"starting stage: {stage}", flush=True)
        reports.append(evaluate(retrievers[stage], args.questions, args.gold, args.k, show_progress=True))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_keys = (
        "retriever",
        "hit_rate_any",
        "hit_rate_all",
        "mrr",
        "mean_returned_hits",
        "full_k_rate",
        "mean_latency_ms",
        "p95_latency_ms",
    )
    print(json.dumps([{key: report[key] for key in summary_keys} for report in reports], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
