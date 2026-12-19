"""Offline audit of v3 over managed originals. No models, jobs or index writes."""

from collections import Counter
import json
import argparse
import hashlib
from sc_rag.ingestion.manifest import write_jsonl
from pathlib import Path
import sqlite3

from sc_rag.ingestion.parent_child import build_document_chunks
from sc_rag.ingestion.validation import validate_parents
from sc_rag.ingestion.parsers import parse_pdf
from sc_rag.settings import Settings
from sc_rag.text import normalize_text
from sc_rag.qa.source_scope import Scope, _regions

CHECKS = {
    "DriveFuzz": (8, "2", ["1125", "48", "Shell script"]),
    "ShadowCatcher": (6, "1", ["607", "597"]),
    "ATLAS": (6, "2", ["DSVT", "74.0/72.1", "PHiM", "Mamba"]),
    "FADE": (14, "4", ["Rain", "10.2", "22.6", "0.2"]),
    "PointDistiller": (7, "5", ["mAP", "NDS"]),
    "OHEM": (8, "5", ["VGG16", "2015"]),
}
REFS = {
    "DriveFuzz": (14, 28, "Dosovitskiy"),
    "PointPillars": (9, 33, "Tuzel"),
    "OHEM": (9, 21, "Microsoft"),
    "PointDistiller": (9, 25, "Lang"),
}


def coverage(text, intervals, limit):
    end = 0
    for a, b, x in intervals:
        assert a <= b <= len(text) and b - a <= limit and text[a:b] == x and not text[end:a].strip()
        end = max(b, end)
    assert not text[end:].strip()


def audit(export=None):
    s = Settings.load(Path(".env"))
    with sqlite3.connect(s.database_path.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        version = json.loads(
            db.execute("SELECT value FROM settings WHERE key='active_index_version'").fetchone()[0]
        )
        docs = db.execute(
            "SELECT paper_id, filename, payload FROM documents WHERE status='ready' AND deleted_at IS NULL ORDER BY filename"
        ).fetchall()
    all_parents = []
    all_children = []
    counts = Counter()
    types = Counter()
    tables = {}
    refs = {}
    for pid, filename, payload in docs:
        info = json.loads(payload)
        path = Path(info["original_path"]).resolve()
        assert path.is_relative_to(s.data_dir.resolve())
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["content_hash"]:
            raise ValueError("PDF checksum mismatch")
        pages = parse_pdf(path).pages
        name = filename.split("_")[1] if "_" in filename else filename
        parents, children = build_document_chunks(
            pages,
            pid,
            info.get("alias", Path(filename).stem),
            info.get("title", Path(filename).stem),
        )
        if export:
            all_parents.extend(parents)
            all_children.extend(children)
        validate_parents({p.parent_id: p for p in parents}, children)
        source = "\n\n".join(normalize_text(t) for _, t in pages)
        coverage(
            source, [(*map(int, p.parent_id.split(":")[-3:-1]), p.text) for p in parents], 4096
        )
        by_parent = {}
        for ch in children:
            by_parent.setdefault(ch.parent_id, []).append((ch.parent_start, ch.parent_end, ch.text))
        for p in parents:
            coverage(p.text, by_parent[p.parent_id], 384)
        for blocks in (parents, children):
            assert {x.page for b in blocks for x in b.page_spans} == set(range(1, len(pages) + 1))
        counts.update(
            documents=1,
            pages=len(pages),
            parents=len(parents),
            children=len(children),
            cross_page_parents=sum(len(p.page_spans) > 1 for p in parents),
            tiny_parents=sum(len(p.text) < 50 for p in parents),
            fallback=sum(p.chunking_strategy == "length" for p in parents + children),
        )
        types.update(p.chunk_type for p in parents)
        if name in CHECKS:
            n, num, required = CHECKS[name]
            raw = _regions([t for _, t in pages], Scope((), section="table", number=num))
            scoped = " ".join(t for page, t in raw if page == n)
            indexed = " ".join(p.text for p in parents if p.table_number == num and p.page == n)
            tables[name] = dict(
                page=n,
                number=num,
                characters=len(scoped),
                missing_lookup=[s for s in required if s not in scoped],
                missing_parent=[s for s in required if s not in indexed],
            )
        if name in REFS:
            n, num, author = REFS[name]
            refs[name] = any(
                c.reference_number == num and c.page_start <= n <= c.page_end and author in c.text
                for c in children
            )
    if export:
        export.mkdir(parents=True, exist_ok=False, mode=0o700)
        write_jsonl(export / "parents.jsonl", all_parents)
        write_jsonl(export / "chunks.jsonl", all_children)
    return dict(
        index_version=version, counts=counts, parents_by_type=types, tables=tables, references=refs
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="New offline preview directory for parent and child JSONL"
    )
    args = parser.parse_args()
    result = audit(args.export)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if any(
        t["missing_lookup"] or t["missing_parent"] for t in result["tables"].values()
    ) or not all(result["references"].values()):
        raise SystemExit(1)
