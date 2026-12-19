"""Recover local parent windows and keep supported text when repacking evidence."""

from collections import defaultdict
from itertools import zip_longest

from ..qa.evidence import EvidencePlan, plan_evidence
from ..models import ParentChunk, SearchHit
from ..ingestion.pages import slice_pages


def origin(parent: ParentChunk) -> int:
    parts = parent.parent_id.rsplit(":", 3)
    return int(parts[-3]) if len(parts) == 4 and parts[-3].isdigit() else 0


def window(parent: ParentChunk, offset: int = 0, size: int = 1700) -> SearchHit:
    """Quote a contiguous region with local offsets, retaining the actual parent identity."""
    start = max(0, min(offset - size // 2, len(parent.text) - size))
    end = min(start + size, len(parent.text))
    spans = slice_pages(parent.page_spans, start, end) if parent.page_spans else None
    meta = parent.structure()
    if spans:
        meta.update(page_start=spans[0].page, page_end=spans[-1].page)
    return SearchHit(
        chunk_id=parent.parent_id,
        paper_id=parent.paper_id,
        alias=parent.alias,
        title=parent.title,
        text=parent.text[start:end],
        page=spans[0].page if spans else parent.page,
        page_spans=spans,
        score=1,
        rank=1,
        **meta,
    )


def lookup(index, paper_id: str, query: str) -> list[SearchHit]:
    """Search only the pinned lexical index using the caller's paper ID."""
    hits = index.search(query, limit=24, paper_ids=frozenset([paper_id])).hits
    added = {}
    for hit in hits:
        parent = hit.parent_context
        if not parent or parent.paper_id != paper_id or parent.chunk_type == "reference":
            continue
        if parent.parent_id not in added:
            added[parent.parent_id] = window(parent, hit.parent_start or 0)
        if len(added) == 3:
            break
    return list(added.values())


def neighbors(parents: list[ParentChunk], anchors: set[str]) -> list[SearchHit]:
    result = []
    for index, parent in enumerate(parents):
        if parent.parent_id not in anchors or parent.chunk_type == "reference":
            continue
        for position in (index - 1, index + 1):
            if not 0 <= position < len(parents):
                continue
            other = parents[position]
            if other.parent_id in anchors or other.chunk_type == "reference":
                continue
            if abs(other.page - parent.page) > 2:
                continue
            result.append(window(other, len(other.text) if position < index else 0, 1250))
    return result


def repack(
    plan: EvidencePlan,
    additions: list[SearchHit],
    *,
    question,
    budget,
    known_aliases,
    anchors: set[str],
    targets: dict,
    restricted: bool,
) -> EvidencePlan:
    """Interleave papers and reject replacements that lose a protected passage."""
    previous = [item.hit for item in plan.evidence]
    pinned = [hit for hit in previous if hit.chunk_id in anchors or restricted]
    queues = defaultdict(dict)
    for hit in [*pinned, *additions, *previous]:
        if hit.paper_id in targets:
            queues[hit.paper_id].setdefault(hit.chunk_id, hit)
    batches = zip_longest(*(queue.values() for queue in queues.values()))
    ordered = [hit for batch in batches for hit in batch if hit is not None]
    updated = plan_evidence(
        question,
        ordered,
        budget,
        known_aliases,
        requested_aliases=plan.requested_aliases,
    )
    new_ids = {item.hit.chunk_id for item in updated.evidence}
    if updated.missing_requested_aliases or not anchors <= new_ids:
        return plan
    retained = {(item.hit.chunk_id, item.text) for item in updated.evidence}
    for item in plan.evidence:
        if (restricted or item.hit.chunk_id in anchors) and (item.hit.chunk_id, item.text) not in retained:
            return plan
    if new_ids <= {hit.chunk_id for hit in previous}:
        return plan
    return updated
