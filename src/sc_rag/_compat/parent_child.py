"""Compatibility entry point for sc_rag.ingestion.parent_child."""

from sc_rag.ingestion.pages import slice_pages, source_checksum, text_checksum
from sc_rag.ingestion.parent_child import build_document_chunks, build_page_chunks, validate_config, windows
from sc_rag.ingestion.validation import load_parents, validate_parents
