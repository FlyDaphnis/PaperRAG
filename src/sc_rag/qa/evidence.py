"""Evidence helpers for grounded answering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from ..models import SearchHit
from ..retrieval.context import merge_parents, filter_redundant_sources
from ..observability import traced


@dataclass(frozen=True)
class ContextBudget:
    max_chunks: int = 10
    max_chars_per_chunk: int | None = None
    max_total_chars: int = 14000


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    hit: SearchHit
    text: str
    source_start: int = 0


@dataclass(frozen=True)
class EvidenceSpan:
    span_id: str
    evidence_id: str
    hit: SearchHit
    text: str


@dataclass(frozen=True)
class EvidencePlan:
    evidence: list[Evidence]
    candidate_count: int
    evidence_aliases: list[str]
    requested_aliases: list[str]
    missing_requested_aliases: list[str]


def select_evidence(
    hits: Sequence[SearchHit], budget: ContextBudget, *, protected_aliases: Sequence[str] = ()
) -> list[Evidence]:
    hits = filter_redundant_sources(merge_parents(hits), protected_aliases=protected_aliases)
    evidence: list[Evidence] = []
    used = 0
    seen: set[str] = set()
    for hit in hits:
        if len(evidence) >= budget.max_chunks:
            break
        remaining = budget.max_total_chars - used
        if remaining <= 0:
            break
        limit = (
            remaining if budget.max_chars_per_chunk is None else min(budget.max_chars_per_chunk, remaining)
        )
        parent = hit.parent_context
        identity = parent.parent_id if parent else hit.chunk_id
        if identity in seen:
            continue
        if parent:
            start = max(
                0, min(hit.parent_start - max(0, (limit - len(hit.text)) // 2), len(parent.text) - limit)
            )
            raw_text = parent.text[start : start + limit]
            child_ids = list(
                dict.fromkeys(
                    child_id
                    for item in hits
                    if item.parent_id == parent.parent_id
                    for child_id in (item.matched_child_ids or [item.chunk_id])
                )
            )
            hit = SearchHit(
                chunk_id=parent.parent_id,
                paper_id=parent.paper_id,
                alias=parent.alias,
                title=parent.title,
                page=parent.page,
                text=parent.text,
                score=hit.score,
                rank=hit.rank,
                matched_child_ids=child_ids,
                page_spans=parent.page_spans,
                redundant_sources=hit.redundant_sources,
                **parent.structure(),
            )
        else:
            start = 0
            raw_text = hit.text[:limit]
        text = raw_text.strip()
        source_start = start + len(raw_text) - len(raw_text.lstrip())
        if not text:
            continue
        seen.add(identity)
        evidence.append(Evidence(f"E{len(evidence) + 1}", hit, text, source_start))
        used += len(text)
    return evidence


def extract_requested_aliases(question: str, known_aliases: Sequence[str]) -> list[str]:
    known = set(known_aliases)
    requested: list[str] = []
    for value in re.findall(r"\[([^\[\]]+)\]", question):
        alias = value.strip()
        if alias in known and alias not in requested:
            requested.append(alias)
    return requested


@traced("select_evidence", inputs=("question", "hits"))
def plan_evidence(
    question: str,
    hits: Sequence[SearchHit],
    budget: ContextBudget,
    known_aliases: Sequence[str],
    *,
    requested_aliases: Sequence[str] | None = None,
) -> EvidencePlan:
    requested = (
        list(requested_aliases)
        if requested_aliases is not None
        else extract_requested_aliases(question, known_aliases)
    )
    prioritized: list[SearchHit] = []
    selected_ids: set[str] = set()
    for alias in requested:
        match = next((hit for hit in hits if hit.alias == alias), None)
        if match is not None:
            prioritized.append(match)
            selected_ids.add(match.chunk_id)
    prioritized.extend(hit for hit in hits if hit.chunk_id not in selected_ids)
    evidence = select_evidence(prioritized, budget, protected_aliases=requested)
    evidence_aliases = list(dict.fromkeys(item.hit.alias for item in evidence))
    missing = [alias for alias in requested if alias not in evidence_aliases]
    return EvidencePlan(evidence, len(hits), evidence_aliases, requested, missing)


def _split_contiguous_spans(evidence: Sequence[Evidence], max_chars: int = 480) -> list[EvidenceSpan]:
    spans: list[EvidenceSpan] = []
    for item in evidence:
        start = 0
        span_number = 1
        while start < len(item.text):
            end = min(start + max_chars, len(item.text))
            if end < len(item.text):
                search_start = start + max_chars // 2
                boundaries = [
                    item.text.rfind(marker, search_start, end)
                    for marker in (". ", "。", "! ", "? ", "！", "？", "\n")
                ]
                boundary = max(boundaries)
                if boundary >= search_start:
                    end = boundary + 1
            text = item.text[start:end].strip()
            if text:
                spans.append(
                    EvidenceSpan(f"{item.evidence_id}.S{span_number}", item.evidence_id, item.hit, text)
                )
                span_number += 1
            start = end
            while start < len(item.text) and item.text[start].isspace():
                start += 1
    return spans


def split_evidence_spans(evidence: Sequence[Evidence], max_chars: int = 480) -> list[EvidenceSpan]:
    if max_chars < 1:
        raise ValueError("Span size must be positive")
    spans: list[EvidenceSpan] = []
    for item in evidence:
        regions = [item]
        if item.hit.page_spans is not None:
            regions = []
            for page_span in item.hit.page_spans:
                start = max(page_span.start, item.source_start)
                end = min(page_span.end, item.source_start + len(item.text))
                if start < end:
                    hit = item.hit.model_copy(update={"page": page_span.page})
                    regions.append(
                        Evidence(
                            item.evidence_id,
                            hit,
                            item.text[start - item.source_start : end - item.source_start],
                        )
                    )
        for number, span in enumerate(_split_contiguous_spans(regions, max_chars), 1):
            spans.append(EvidenceSpan(f"{item.evidence_id}.S{number}", item.evidence_id, span.hit, span.text))
    return spans
