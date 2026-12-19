"""Compatibility entry point for sc_rag.retrieval.diversity."""

from sc_rag.retrieval.context import (
    filter_redundant_sources,
    merge_parents,
    safely_redundant,
    text_tokens,
    token_overlap,
)
from sc_rag.retrieval.diversity import deduplicate, mmr_order, overlap, signature
