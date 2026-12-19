"""Fuse reciprocal ranks before applying the optional semantic reranker."""

from typing import Sequence

from ..models import SearchHit
from ..observability import traced


@traced("rrf", inputs=("bm25_hits", "dense_hits", "rrf_k"))
def reciprocal_rank_fusion(
    bm25_hits: Sequence[SearchHit],
    dense_hits: Sequence[SearchHit],
    rrf_k: int = 60,
) -> list[SearchHit]:
    fused: dict[str, SearchHit] = {}
    scores: dict[str, float] = {}
    for source, hits in (("bm25", bm25_hits), ("dense", dense_hits)):
        for rank, hit in enumerate(hits, start=1):
            if hit.chunk_id not in fused:
                fused[hit.chunk_id] = hit.model_copy(deep=True)
                scores[hit.chunk_id] = 0.0
            scores[hit.chunk_id] += 1.0 / (rrf_k + rank)
            if source == "bm25":
                fused[hit.chunk_id].bm25_rank = rank
            else:
                fused[hit.chunk_id].dense_rank = rank
    ordered = sorted(fused.values(), key=lambda hit: (-scores[hit.chunk_id], hit.chunk_id))
    for rank, hit in enumerate(ordered, start=1):
        hit.rank = rank
        hit.rrf_score = round(scores[hit.chunk_id], 8)
        hit.score = hit.rrf_score
    return ordered
