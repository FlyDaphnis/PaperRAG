"""Candidate deduplication, maximal marginal relevance and per-paper limits."""

from typing import Sequence

from ..models import SearchHit


def signature(text: str) -> str:
    return " ".join(text.casefold().split())


def overlap(left: str, right: str) -> float:
    # Character shingles also work for text without whitespace (e.g. Chinese).
    def shingles(text: str) -> set[str]:
        text = signature(text)
        return {text[i : i + 3] for i in range(max(1, len(text) - 2))}

    a, b = shingles(left), shingles(right)
    return len(a & b) / max(1, len(a | b))


def deduplicate(hits: Sequence[SearchHit]) -> list[SearchHit]:
    result: list[SearchHit] = []
    seen = {}
    for original in hits:
        # Scope signatures to the exact source region: repeated text on another
        # page/parent is independent evidence, not disposable provenance.
        key = (
            original.paper_id,
            original.alias,
            original.page,
            original.parent_id,
            original.parent_start,
            signature(original.text),
        )
        if key in seen:
            hit = seen[key]
            hit.matched_child_ids = list(
                dict.fromkeys([*hit.matched_child_ids, original.chunk_id, *original.matched_child_ids])
            )
            hit.bm25_rank = hit.bm25_rank or original.bm25_rank
            hit.dense_rank = hit.dense_rank or original.dense_rank
        else:
            hit = original.model_copy(deep=True)
            seen[key] = hit
            result.append(hit)
    return result


def mmr_order(hits: Sequence[SearchHit], weight: float = 0.7) -> list[SearchHit]:
    """Stable MMR after reranking, retaining all sources and numeric variants."""
    remaining = list(hits)
    selected: list[SearchHit] = []
    if not remaining:
        return selected
    low, high = min(h.score for h in hits), max(h.score for h in hits)

    def utility(hit: SearchHit) -> float:
        relevance = (hit.score - low) / (high - low) if high > low else 1.0
        redundancy = max((overlap(hit.text, other.text) for other in selected), default=0.0)
        return weight * relevance - (1 - weight) * redundancy

    while remaining:
        best = max(range(len(remaining)), key=lambda i: utility(remaining[i]))
        selected.append(remaining.pop(best))
    return selected


def apply_paper_diversity(hits: Sequence[SearchHit], limit: int, max_per_paper: int) -> list[SearchHit]:
    selected: list[SearchHit] = []
    paper_counts: dict[str, int] = {}
    parent_hits: dict[tuple[str, str], SearchHit] = {}
    for hit in hits:
        parent_key = (hit.paper_id, hit.parent_id) if hit.parent_id else None
        if parent_key in parent_hits:
            representative = parent_hits[parent_key]
            representative.matched_child_ids = list(
                dict.fromkeys([*representative.matched_child_ids, hit.chunk_id, *hit.matched_child_ids])
            )
            continue
        if len(selected) >= limit:
            continue
        if paper_counts.get(hit.paper_id, 0) >= max_per_paper:
            continue
        representative = hit.model_copy(deep=True)
        if parent_key:
            representative.matched_child_ids = list(dict.fromkeys([hit.chunk_id, *hit.matched_child_ids]))
            parent_hits[parent_key] = representative
        selected.append(representative)
        paper_counts[hit.paper_id] = paper_counts.get(hit.paper_id, 0) + 1
    for rank, hit in enumerate(selected, start=1):
        hit.rank = rank
    return selected
