"""Canonical source coordinates and checksums shared by ingestion and retrieval."""

import hashlib
import json

from ..models import PageSpan
from ..text import normalize_text


def text_checksum(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def source_checksum(text: str, page_spans: list[PageSpan] | None) -> str:
    if page_spans is None:
        return text_checksum(text)
    return text_checksum(
        json.dumps({"text": text, "pages": [span.model_dump() for span in page_spans]}, sort_keys=True)
    )


def slice_pages(page_spans: list[PageSpan], start: int, end: int) -> list[PageSpan]:
    return [
        PageSpan(page=span.page, start=max(start, span.start) - start, end=min(end, span.end) - start)
        for span in page_spans
        if max(start, span.start) < min(end, span.end)
    ]


def normalize_pages(pages: list[tuple[int, str]]) -> tuple[str, list[PageSpan]]:
    if any(page < 1 for page, _ in pages) or any(
        pages[index][0] >= pages[index + 1][0] for index in range(len(pages) - 1)
    ):
        raise ValueError("Source pages must have increasing positive page numbers")
    parts, page_map = [], []
    position = 0
    for page, raw_text in pages:
        normalized = normalize_text(raw_text)
        if not normalized:
            continue
        if parts:
            position += 2
        page_map.append(PageSpan(page=page, start=position, end=position + len(normalized)))
        parts.append(normalized)
        position += len(normalized)
    return "\n\n".join(parts), page_map
