from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import fitz

from .bibliography import bibliography_regions
from ..models import Chunk, ParentChunk
from .parent_child import build_document_chunks, validate_config
from ..text import normalize_text


def load_manifest(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def split_page(text: str, target_chars: int = 1400, overlap_chars: int = 180) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(paragraphs) == 1:
        paragraphs = [part.strip() for part in re.split(r"(?<=[.!?。！？])\s+", text) if part.strip()]

    chunks: list[str] = []
    current = ""
    for part in paragraphs:
        if current and len(current) + len(part) + 1 > target_chars:
            chunks.append(current)
            overlap = current[-overlap_chars:] if overlap_chars else ""
            current = f"{overlap} {part}".strip()
        else:
            current = f"{current} {part}".strip()
    if current:
        chunks.append(current)
    return chunks


_REFERENCES_HEADING = re.compile(
    r"^\s*(?:references|bibliography|参考文献|引用文献)\s*:?\s*$",
    re.IGNORECASE,
)


def strip_references_section(text: str) -> str:
    """Legacy opt-in helper. Ingestion keeps references as independent records."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if _REFERENCES_HEADING.fullmatch(line):
            return "\n".join(lines[:index]).strip()
    return text


def iter_chunks(manifest_path: Path, repo_root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for paper in load_manifest(manifest_path):
        pdf_path = repo_root / str(paper["relative_path"])
        with fitz.open(pdf_path) as document:
            pages = [page.get_text("text") for page in document]
            text = "\n\n".join(pages)
            regions = list(bibliography_regions(text))
            base = 0
            for page_index, page in enumerate(pages, start=1):
                local_index = 0
                for region in regions:
                    start, end = max(base, region.start), min(base + len(page), region.end)
                    if start >= end:
                        continue
                    for part in split_page(text[start:end]):
                        identity = f"{paper['paper_id']}:{page_index}:{local_index}"
                        suffix = hashlib.sha1(identity.encode()).hexdigest()[:10]
                        chunks.append(
                            Chunk(
                                chunk_id=f"{paper['paper_id']}-{page_index}-{local_index}-{suffix}",
                                paper_id=str(paper["paper_id"]),
                                alias=str(paper["alias"]),
                                title=str(paper["title"]),
                                page=page_index,
                                text=part,
                                chunk_type=region.kind,
                                chunking_strategy="legacy",
                                page_start=page_index,
                                page_end=page_index,
                                reference_number=int(region.number) if region.number else None,
                            )
                        )
                        local_index += 1
                base += len(page) + 2
    return chunks


def iter_parent_child_chunks(
    manifest_path: Path,
    repo_root: Path,
    *,
    parent_chars: int = 4096,
    chunk_overlap: int = 50,
    child_chars: int = 384,
) -> tuple[list[ParentChunk], list[Chunk]]:
    parents: list[ParentChunk] = []
    children: list[Chunk] = []
    validate_config(parent_chars, child_chars, chunk_overlap)
    for paper in load_manifest(manifest_path):
        with fitz.open(repo_root / str(paper["relative_path"])) as document:
            pages = [(page_number, page.get_text("text")) for page_number, page in enumerate(document, 1)]
            doc_parents, doc_children = build_document_chunks(
                pages,
                str(paper["paper_id"]),
                str(paper["alias"]),
                str(paper["title"]),
                parent_chars=parent_chars,
                chunk_overlap=chunk_overlap,
                child_chars=child_chars,
            )
            parents.extend(doc_parents)
            children.extend(doc_children)
    return parents, children


def write_jsonl(path: Path, chunks: list[Chunk] | list[ParentChunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            # ensure_ascii also escapes U+2028/U+2029 found in some publisher PDFs,
            # preserving the one-physical-line-per-record JSONL contract.
            handle.write(json.dumps(chunk.model_dump(), ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build page-aware chunks from the SC corpus")
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/papers.jsonl"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("artifacts/chunks.jsonl"))
    parser.add_argument("--chunking", choices=("parent-child", "legacy"), default="parent-child")
    parser.add_argument("--parent-chars", type=int, default=4096)
    parser.add_argument(
        "--chunk-overlap", type=int, default=50, help="Shared knowledge-base overlap inherited by parents"
    )
    parser.add_argument("--child-chars", type=int, default=384)
    args = parser.parse_args()
    if args.chunking == "parent-child":
        parent_path = args.output.with_name("parents.jsonl")
        if parent_path == args.output:
            parser.error("--output must not be named parents.jsonl")
        parents, chunks = iter_parent_child_chunks(
            args.manifest,
            args.repo_root,
            parent_chars=args.parent_chars,
            chunk_overlap=args.chunk_overlap,
            child_chars=args.child_chars,
        )
        write_jsonl(parent_path, parents)
    else:
        chunks = iter_chunks(args.manifest, args.repo_root)
    write_jsonl(args.output, chunks)
    print(f"wrote {len(chunks)} page-aware chunks to {args.output}")


if __name__ == "__main__":
    main()
