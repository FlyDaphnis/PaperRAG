"""Compatibility entry point for sc_rag.retrieval.hybrid."""

from sc_rag.retrieval.diversity import apply_paper_diversity, deduplicate, mmr_order
from sc_rag.retrieval.fusion import reciprocal_rank_fusion
from sc_rag.retrieval.hybrid import DenseRetriever, HybridRetriever, main
from sc_rag.retrieval.rerank import DEFAULT_RERANKER_MODEL, CrossEncoderReranker, Reranker

if __name__ == "__main__":
    main()
