"""Create parent contexts and searchable children from disjoint structural regions."""

from __future__ import annotations

from collections.abc import Iterator

from ..models import Chunk, ParentChunk, PageSpan
from . import structure
from .bibliography import Region
from .pages import normalize_pages, slice_pages, source_checksum


def validate_config(parent_chars: int, child_chars: int, chunk_overlap: int) -> None:
    if not 512 <= parent_chars <= 8192 or parent_chars % 64:
        raise ValueError("Parent size must be 512–8192 characters in steps of 64")
    if not 64 <= child_chars <= 2048 or child_chars % 32:
        raise ValueError("Child size must be 64–2048 characters in steps of 32")
    if child_chars > parent_chars:
        raise ValueError("Child size must not exceed parent size")
    if not 0 <= chunk_overlap <= 500 or chunk_overlap >= parent_chars:
        raise ValueError("chunk_overlap must be 0–500 and smaller than parent size")


def windows(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0")
    spans = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = max(
                text.rfind(marker, start + max(size // 2, overlap + 1), end)
                for marker in (". ", "。", "! ", "? ", "\n", " ")
            )
            if boundary >= 0:
                end = boundary + 1
        trimmed_start, trimmed_end = start, end
        while trimmed_start < trimmed_end and text[trimmed_start].isspace():
            trimmed_start += 1
        while trimmed_end > trimmed_start and text[trimmed_end - 1].isspace():
            trimmed_end -= 1
        if trimmed_start < trimmed_end:
            spans.append((trimmed_start, trimmed_end))
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return spans


def build_page_chunks(
    text: str,
    paper_id: str,
    alias: str,
    title: str,
    page: int,
    *,
    parent_chars: int = 4096,
    chunk_overlap: int = 50,
    child_chars: int = 384,
) -> tuple[list[ParentChunk], list[Chunk]]:
    return build_document_chunks(
        [(page, text)],
        paper_id,
        alias,
        title,
        parent_chars=parent_chars,
        chunk_overlap=chunk_overlap,
        child_chars=child_chars,
    )


def _region_metadata(region: Region) -> dict:
    return dict(
        chunk_type=region.kind,
        section_path=list(region.path),
        caption=region.caption,
        table_number=region.number if region.kind == "table" else None,
        figure_number=region.number if region.kind == "figure_caption" else None,
        reference_number=(int(region.number) if region.kind == "reference" and region.number else None),
        chunking_version="parent-child-v3",
    )


def _parents(
    text: str,
    page_map: list[PageSpan],
    source: dict,
    parent_chars: int,
    chunk_overlap: int,
) -> Iterator[ParentChunk]:
    for region in structure.regions(text, page_map):
        content = text[region.start : region.end]
        if not content.strip():
            continue
        metadata = _region_metadata(region)
        offsets, strategy = structure.split(
            content,
            parent_chars,
            min(chunk_overlap, parent_chars // 2),
            slice_pages(page_map, region.start, region.end),
            region.kind,
            windows,
        )
        for local_start, local_end in offsets:
            start, end = region.start + local_start, region.start + local_end
            parent_text = text[start:end]
            parent_pages = slice_pages(page_map, start, end)
            checksum = source_checksum(parent_text, parent_pages)
            yield ParentChunk(
                parent_id=f"{source['paper_id']}:doc:parent:{start}:{end}:{checksum[:16]}",
                page=parent_pages[0].page,
                text=parent_text,
                checksum=checksum,
                page_spans=parent_pages,
                chunking_strategy=strategy,
                page_start=parent_pages[0].page,
                page_end=parent_pages[-1].page,
                **source,
                **metadata,
            )


def _children(parent: ParentChunk, child_chars: int) -> Iterator[Chunk]:
    offsets, strategy = structure.split(
        parent.text,
        child_chars,
        child_chars // 5,
        parent.page_spans,
        parent.chunk_type,
        windows,
    )
    for start, end in offsets:
        pages = slice_pages(parent.page_spans, start, end)
        yield Chunk(
            chunk_id=f"{parent.parent_id}:child:{start}:{end}",
            paper_id=parent.paper_id,
            alias=parent.alias,
            title=parent.title,
            page=pages[0].page,
            text=parent.text[start:end],
            parent_id=parent.parent_id,
            parent_start=start,
            parent_end=end,
            parent_checksum=parent.checksum,
            page_spans=pages,
            chunking_version=parent.chunking_version,
            chunking_strategy=strategy,
            page_start=pages[0].page,
            page_end=pages[-1].page,
            chunk_type=parent.chunk_type,
            section_path=parent.section_path,
            caption=parent.caption,
            table_number=parent.table_number,
            figure_number=parent.figure_number,
            reference_number=parent.reference_number,
        )


def build_document_chunks(
    pages: list[tuple[int, str]],
    paper_id: str,
    alias: str,
    title: str,
    *,
    parent_chars: int = 4096,
    chunk_overlap: int = 50,
    child_chars: int = 384,
) -> tuple[list[ParentChunk], list[Chunk]]:
    validate_config(parent_chars, child_chars, chunk_overlap)
    text, page_map = normalize_pages(pages)
    source = dict(paper_id=paper_id, alias=alias, title=title)
    parents, children = [], []
    for parent in _parents(text, page_map, source, parent_chars, chunk_overlap):
        parents.append(parent)
        children.extend(_children(parent, child_chars))
    return parents, children
