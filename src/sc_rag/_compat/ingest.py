"""Compatibility entry point for sc_rag.ingestion.manifest."""

from sc_rag.ingestion.manifest import (
    iter_chunks,
    iter_parent_child_chunks,
    load_manifest,
    main,
    split_page,
    strip_references_section,
    write_jsonl,
)

if __name__ == "__main__":
    main()
