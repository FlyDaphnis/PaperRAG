"""Merge overlapping parent evidence and filter near duplicates without losing provenance."""

from __future__ import annotations

import re
from typing import Sequence

from ..ingestion.pages import slice_pages, source_checksum
from ..models import PageSpan, ParentChunk, SearchHit
from .diversity import signature


def _bounds(parent: ParentChunk) -> tuple[int, int] | None:
    match = re.fullmatch(re.escape(parent.paper_id) + r":doc:parent:(\d+):(\d+):[0-9a-f]+", parent.parent_id)
    if not match or parent.page_spans is None:
        return None
    start, end = map(int, match.groups())
    return (start, end) if end - start == len(parent.text) else None


def _merge_pages(
    first: ParentChunk, second: ParentChunk, first_start: int, second_start: int
) -> list[PageSpan]:
    start = min(first_start, second_start)
    pages = {}
    for parent, offset in ((first, first_start - start), (second, second_start - start)):
        for span in parent.page_spans:
            left, right = span.start + offset, span.end + offset
            previous = pages.get(span.page, (left, right))
            pages[span.page] = (min(left, previous[0]), max(right, previous[1]))
    return [PageSpan(page=page, start=left, end=right) for page, (left, right) in sorted(pages.items())]


def _merge_pair(first: SearchHit, second: SearchHit) -> bool:
    primary, other = first.parent_context, second.parent_context
    if primary is None or other is None:
        return False
    fields = ("paper_id", "alias", "title", "chunk_type", "section_path", "reference_number", "table_number")
    if any(getattr(primary, field) != getattr(other, field) for field in fields):
        return False
    primary_bounds, other_bounds = _bounds(primary), _bounds(other)
    if primary_bounds is None or other_bounds is None:
        return False
    first_start, first_end = primary_bounds
    second_start, second_end = other_bounds
    shared_start, shared_end = max(first_start, second_start), min(first_end, second_end)
    if shared_start >= shared_end:
        return False
    overlap = primary.text[shared_start - first_start : shared_end - first_start]
    if overlap != other.text[shared_start - second_start : shared_end - second_start]:
        return False
    if primary.text.count(overlap) != 1 or other.text.count(overlap) != 1:
        return False
    if slice_pages(primary.page_spans, shared_start - first_start, shared_end - first_start) != slice_pages(
        other.page_spans,
        shared_start - second_start,
        shared_end - second_start,
    ):
        return False

    start, end = min(first_start, second_start), max(first_end, second_end)
    if first_start <= second_start:
        text = primary.text + other.text[first_end - second_start :]
    else:
        text = other.text + primary.text[second_end - first_start :]
    spans = _merge_pages(primary, other, first_start, second_start)
    checksum = source_checksum(text, spans)
    parent = primary.model_copy(
        update=dict(
            text=text,
            page=spans[0].page,
            page_spans=spans,
            checksum=checksum,
            parent_id=f"{primary.paper_id}:doc:parent:{start}:{end}:{checksum[:16]}",
        )
    )
    if parent.page_start is not None:
        parent.page_start, parent.page_end = spans[0].page, spans[-1].page
    first.parent_context = parent
    first.parent_id = parent.parent_id
    first.parent_start += first_start - start
    first.parent_end += first_start - start
    first.parent_checksum = checksum
    first.matched_child_ids = list(
        dict.fromkeys(
            [
                first.chunk_id,
                *first.matched_child_ids,
                second.chunk_id,
                *second.matched_child_ids,
            ]
        )
    )
    return True


def _merge_first_overlap(hits: list[SearchHit]) -> bool:
    for index, first in enumerate(hits):
        if first.parent_context is None:
            continue
        for position in range(index + 1, len(hits)):
            if _merge_pair(first, hits[position]):
                hits.pop(position)
                return True
    return False


def merge_parents(hits: Sequence[SearchHit]) -> list[SearchHit]:
    """Restart at the highest ranked hit after each merge to catch new overlaps."""
    result = [hit.model_copy(deep=True) for hit in hits]
    while _merge_first_overlap(result):
        pass
    return result


def text_tokens(text: str) -> list[str]:
    """Casefolded English words/numbers and individual CJK characters."""
    return re.findall(
        r"[a-z]+(?:[’\x27][a-z]+)?|[+-]?\d+(?:[.,]\d+)*%?|[\u3400-\u9fff]|[^\W\d_]+", text.casefold()
    )


def token_overlap(left: str, right: str) -> float:
    """Multiset Jaccard: sum(min token counts) / sum(max token counts)."""
    from collections import Counter

    a, b = Counter(text_tokens(left)), Counter(text_tokens(right))
    return sum((a & b).values()) / max(1, sum((a | b).values()))


def safely_redundant(left: str, right: str, threshold: float = 0.85) -> bool:
    a, b = signature(left), signature(right)
    if a == b:
        return True
    # Conservatively retain any nonidentical passage containing numbers or
    # negation. Equal number sets cannot prove equal associations/polarity.
    sensitive = r"\d|\b(?:no|not|never|neither|nor|without|cannot|unable|lack|lacks|except)\b|n[’\x27]t\b|[不无未非没]|缺乏|禁止"
    if re.search(sensitive, a) or re.search(sensitive, b):
        return False
    if not text_tokens(a) or not text_tokens(b):
        return False
    # Only discard a contained candidate when the retained text contains it.
    return b in a or token_overlap(a, b) >= threshold


def filter_redundant_sources(
    hits: Sequence[SearchHit], *, protected_aliases: Sequence[str] = ()
) -> list[SearchHit]:
    """Stable .85 filtering of expanded evidence before top-k/budget packing.

    Retain canonical original text; redundant records are provenance, not
    permission to cite a canonical quotation as another source's quotation.
    """
    protected = set(protected_aliases)
    result: list[SearchHit] = []

    def text_of(hit):
        return hit.parent_context.text if hit.parent_context else hit.text

    for original in hits:
        hit = original.model_copy(deep=True)
        representative = next(
            (
                kept
                for kept in result
                if not (
                    (kept.paper_id, kept.alias) != (hit.paper_id, hit.alias)
                    and (kept.alias in protected or hit.alias in protected)
                )
                and safely_redundant(text_of(kept), text_of(hit))
            ),
            None,
        )
        if representative is None:
            result.append(hit)
            continue
        parent = hit.parent_context
        source = {
            key: getattr(hit, key) for key in ("paper_id", "alias", "title", "page", "chunk_id", "text")
        }
        source.update(
            parent_id=hit.parent_id,
            parent_start=hit.parent_start,
            parent_end=hit.parent_end,
            parent_checksum=hit.parent_checksum,
            page_spans=[s.model_dump() for s in hit.page_spans] if hit.page_spans is not None else None,
            matched_child_ids=hit.matched_child_ids,
            parent_context=parent.model_dump() if parent else None,
        )
        for record in [source, *hit.redundant_sources]:
            if record not in representative.redundant_sources:
                representative.redundant_sources.append(record)
    return result
