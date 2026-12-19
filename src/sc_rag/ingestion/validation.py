"""Validate source identity, structural metadata and page maps on disk and in memory."""

from pathlib import Path

from ..models import Chunk, ParentChunk
from .pages import slice_pages, source_checksum


def _validate_parent(parent_id: str, parent: ParentChunk) -> None:
    if parent_id != parent.parent_id or parent.checksum != source_checksum(parent.text, parent.page_spans):
        raise ValueError("Parent identity/checksum mismatch")
    if parent.chunking_version == "parent-child-v3":
        if (
            not parent.page_spans
            or parent.page_start != parent.page
            or parent.page_end != parent.page_spans[-1].page
            or not parent.chunk_type
        ):
            raise ValueError("Invalid structural parent metadata")
    if parent.page_spans is not None:
        previous_end, previous_page = 0, 0
        for span in parent.page_spans:
            if not previous_end <= span.start < span.end <= len(parent.text) or span.page <= previous_page:
                raise ValueError("Invalid parent page map")
            if parent.text[previous_end : span.start].strip():
                raise ValueError("Parent page map leaves text unmapped")
            previous_end, previous_page = span.end, span.page
        if (
            not parent.page_spans
            or parent.page != parent.page_spans[0].page
            or parent.text[previous_end:].strip()
        ):
            raise ValueError("Parent page map does not cover source text")
    elif parent.chunking_version in ("parent-child-v2", "parent-child-v3"):
        raise ValueError("Document chunks require page maps")


def _validate_child(parent: ParentChunk, child: Chunk) -> None:
    if any(
        getattr(parent, field) != getattr(child, field)
        for field in ("paper_id", "alias", "title", "chunking_version")
    ):
        raise ValueError("Child and parent source metadata differ")
    if parent.chunking_version == "parent-child-v3":
        if (
            not child.page_spans
            or child.page_start != child.page
            or child.page_end != child.page_spans[-1].page
            or any(
                getattr(child, k) != getattr(parent, k)
                for k in (
                    "chunk_type",
                    "section_path",
                    "reference_number",
                    "table_number",
                    "figure_number",
                    "caption",
                )
            )
        ):
            raise ValueError("Invalid structural child metadata")
    if parent.page_spans is not None:
        expected_pages = slice_pages(parent.page_spans, child.parent_start, child.parent_end)
        if not expected_pages or child.page_spans != expected_pages or child.page != expected_pages[0].page:
            raise ValueError("Child page map does not match parent")
    elif child.page != parent.page or child.page_spans is not None:
        raise ValueError("Legacy child and parent pages differ")
    if (
        parent.checksum != child.parent_checksum
        or child.text != parent.text[child.parent_start : child.parent_end]
    ):
        raise ValueError("Child text/offsets do not match canonical parent")


def validate_parents(parents: dict[str, ParentChunk], chunks: list[Chunk]) -> None:
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")
    for parent_id, parent in parents.items():
        _validate_parent(parent_id, parent)
    for child in chunks:
        if child.parent_id is None:
            continue
        parent = parents.get(child.parent_id)
        if parent is None:
            raise ValueError(f"Missing parent: {child.parent_id}")
        _validate_child(parent, child)


def load_parents(path: Path, chunks: list[Chunk]) -> dict[str, ParentChunk]:
    if not any(chunk.parent_id is not None for chunk in chunks):
        return {}
    if not path.exists():
        raise ValueError(f"Parent index is missing: {path}. Re-run ingest.")
    with path.open(encoding="utf-8") as handle:
        records = [ParentChunk.model_validate_json(line) for line in handle if line.strip()]
    parents = {parent.parent_id: parent for parent in records}
    if len(parents) != len(records):
        raise ValueError("Duplicate parent IDs")
    validate_parents(parents, chunks)
    return parents
