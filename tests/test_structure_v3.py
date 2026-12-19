"""Regression tests for the structure-aware indexing path."""

import json

import numpy as np
import pytest
from qdrant_client import QdrantClient

from sc_rag import structure
from sc_rag.dense import passage_text
from sc_rag.evidence import ContextBudget, select_evidence, split_evidence_spans
from sc_rag.ingest import write_jsonl, iter_parent_child_chunks, iter_chunks
from sc_rag.parent_child import build_document_chunks, validate_parents
from sc_rag.search import BM25Index
from sc_rag.source_scope import Scope, _regions
from sc_rag.qdrant_store import index_chunks, point_id, QdrantDenseIndex
from sc_rag.parsers import parse_pdf


def split(*pages, **kw):
    return build_document_chunks(list(enumerate(pages, 1)), "doc", "Example", "Title", **kw)


def test_reference_isolation_with_continuation_and_appendix():
    parents, children = split(
        "Body [3].\nREFERENCES\n[3] Older paper", "continued\n[4] Last work\nAppendix A\nBody again"
    )
    assert [p.chunk_type for p in parents] == ["body", "reference", "reference", "appendix"]
    assert [p.reference_number for p in parents] == [None, 3, 4, None]
    assert parents[1].page_end == 2
    assert parents[1].text.endswith("continued")
    assert children[2].text == "[4] Last work"
    assert all("Older" not in c.text for c in children if c.chunk_type != "reference")
    assert all(p.chunking_version == "parent-child-v3" for p in parents)
    assert children[0].reference_number is None


@pytest.mark.parametrize(
    "header", ["## Bibliography", "参考文献", "VII. REFERENCES", "7 References"]
)
def test_reference_number_formats_and_year(header):
    ps, _ = split("body\n" + header + "\n1.\nLiu et al.\n2018. Some work\n2. Miller et al.")
    assert [p.reference_number for p in ps] == [None, 1, 2]
    assert "2018" in ps[1].text


def test_parsers_and_cli_preserve_reference_only_pages(tmp_path):
    import pymupdf

    path = tmp_path / "p.pdf"
    with pymupdf.open() as doc:
        for page in ["Body", "References\n[1] Example", "[2] Another paper"]:
            doc.new_page().insert_text((50, 50), page)
        doc.save(path)
    m = tmp_path / "papers.jsonl"
    m.write_text(json.dumps(dict(relative_path="p.pdf", paper_id="p", alias="P", title="Paper")))
    for chunks in [iter_chunks(m, tmp_path), iter_parent_child_chunks(m, tmp_path)[1]]:
        assert [(c.page, c.reference_number) for c in chunks] == [(1, None), (2, 1), (3, 2)]
    assert "Example" in parse_pdf(path).pages[1][1]


@pytest.mark.parametrize(
    "cell", ["440\nPython", "98.9\nPedestrian", "9\nCenterFormer [30]", "25.8\nFault"]
)
def test_table_cells_are_not_new_sections(cell):
    text = f"Table 2: Counts\nLabel\n{cell}\nLast Row\n597\n5\nIMPLEMENTATION\noutside"
    [(page, fragment)] = _regions([text], Scope((), section="table", number="2"))
    assert page == 1 and "597" in fragment and "outside" not in fragment
    parents, children = split(text)
    assert parents[0].text == fragment.strip()
    assert children[0].chunk_type == "table" and children[0].table_number == "2"


def test_table_longer_than_2400_chars_stops_before_next_caption():
    txt = "TABLE II: Sizes\n" + "Row 15\n" * 500 + "Last 1\nTable 3: Other\nunrelated"
    [(page, t)] = _regions([txt], Scope((), section="table", number="2"))
    assert "Last 1" in t and "Other" not in t
    parents, children = split(txt, parent_chars=512, child_chars=64)
    rows = [c for c in children if c.table_number == "2"]
    assert len(rows) > 5 and all(len(c.text) <= 64 for c in rows)
    assert all(c.text.splitlines()[-1] in ("Row 15", "Last 1") for c in rows)
    assert "TABLE II: Sizes" in passage_text(rows[-1])
    assert "TABLE II" not in rows[-1].text


def test_multilingual_hierarchy_and_section_context():
    parents, children = split(
        "Abstract—We evaluated performance.\n1. Introduction\nintro\n2 Experiments\nsetup\n2.1 Protocol\n"
        + "sample " * 90
        + "\n第三章 性能\n第 1 节 验证\n数据\nKapitel 4. Ergebnisse\nTest",
        child_chars=96,
    )
    assert parents[0].chunk_type == "abstract"
    assert any(p.section_path == ["第三章 性能", "第 1 节 验证"] for p in parents)
    assert parents[-1].section_path == ["Kapitel 4. Ergebnisse"]
    row = next(c for c in children if c.parent_start and "sample" in c.text)
    assert row.section_path == ["2 Experiments", "2.1 Protocol"]
    assert "Protocol" not in row.text and "Protocol" in row.retrieval_text()
    assert row.chunk_type == "experiment"


def test_atomic_regions_and_exact_text():
    fence = chr(96) * 3
    src = (
        "# Heading\nBody\n"
        + fence
        + "\nReferences\n[4] not a book\n3. Title\n"
        + fence
        + "\n$$\n2. No section\n$$\n|Name|Cost|\n|---|---|\n|A|10|\nFigure 3: Our\narchitecture.\n## Next\nEnd"
    )
    ps, cs = split(src)
    assert [p.chunk_type for p in ps] == [
        "section",
        "code",
        "equation",
        "table",
        "figure_caption",
        "section",
    ]
    assert ps[4].figure_number == "3" and ps[4].caption.endswith("architecture.")
    assert all(c.section_path == ["Heading"] for c in cs[:-1])
    assert ps[-1].section_path == ["Heading", "Next"]
    assert all(p.text in src for p in ps)


def test_reject_invalid_packing_and_use_length(monkeypatch):
    monkeypatch.setattr(structure, "_pack", lambda *a: iter([(0, 2)]))
    parents, children = split("data " * 170, parent_chars=512, child_chars=128)
    assert all(c.chunking_strategy == "length" for c in parents + children)
    assert children[-1].text.endswith("data")


def test_metadata_survives_jsonl_qdrant_bm25_and_evidence(tmp_path):
    ps, cs = split(
        "1. Experiments\nSome data\nTable 7: Measurements\nA 99\nB 63\nReferences\n[9] Smith 2017"
    )
    write_jsonl(tmp_path / "parents.jsonl", ps)
    write_jsonl(tmp_path / "chunks.jsonl", cs)
    index = BM25Index.from_jsonl(tmp_path / "chunks.jsonl")
    hit = index.search("Measurements", 1).hits[0]
    assert hit.table_number == "7" and hit.section_path == ["1. Experiments"]
    ev = select_evidence([hit], ContextBudget())
    assert ev[0].hit.table_number == "7"
    assert all(s.text in ps[1].text for s in split_evidence_spans(ev))

    class Model:
        model_name = "test"

        def encode(self, items, **kw):
            return np.asarray([[1.0, 0.0] if "Smith" in x else [0.0, 1.0] for x in items])

    client = QdrantClient(":memory:")
    try:
        index_chunks(cs, Model(), client, "docs")
        result = QdrantDenseIndex(cs, Model(), client, "docs").search("Smith", 1).hits[0]
        assert result.reference_number == 9
        payload = client.retrieve("docs", ids=[point_id(result.chunk_id)])[0].payload
        assert payload["chunk_type"] == "reference" and payload["page_start"] == 1
        assert payload["section_path"] == ["References"]
    finally:
        client.close()
    cs[0].section_path = ["tampered"]
    with pytest.raises(ValueError, match="structural child"):
        validate_parents(index.parents, cs)


def test_column_and_toc_are_not_bibliographies():
    parents, _ = split(
        "Bibliography\n197\n1. Introduction\nBody\nTable 1: Summary\nName\nReferences\nA\n[31]\n20\n"
        "2. Results\nstill body\nReferences\n[1] Smith 2017\n257. Springer, 2019.\n[2] Kim 2019"
    )
    refs = [p for p in parents if p.chunk_type == "reference"]
    assert [p.reference_number for p in refs] == [1, 2]
    assert "257. Springer" in refs[0].text
    assert "still body" not in refs[0].text
    assert any("References\nA\n[31]" in p.text for p in parents if p.chunk_type == "table")


def test_table_scope_for_explicit_continuation_and_page_limit():
    pages = ["TABLE IV: Data\nPart 1\n1", "Table 4 (continued)\nPart 2\n2\n5. Conclusions\nother"]
    both = _regions(pages, Scope((), section="table", number="4"))
    assert len(both) == 2 and "Part 2" in both[1][1] and "other" not in both[1][1]
    only = _regions(pages, Scope((), pages=(2,), section="table", number="IV"))
    assert only == both[1:]


def test_docreader_reference_mapping():
    from sc_rag.parsers import _adapt_stream
    from sc_rag.proto import docreader_pb2 as pb

    text = "Body\n\n## References\n[1] retained"
    frame = pb.ReadStreamResponse(
        meta=pb.ReadStreamMeta(
            markdown_content=text,
            metadata={"page_count": "2", "scanned_page_count": "0"},
            source_blocks=[
                pb.SourceBlock(
                    start=start, end=end, locator_json=json.dumps({"type": "pdf", "page": page})
                )
                for start, end, page in ((0, 4, 1), (6, len(text), 2))
            ],
        )
    )
    parsed = _adapt_stream([frame], 2, "fixture", [])
    parents, children = build_document_chunks(parsed.pages, "P", "P", "P")
    assert children[-1].page == 2 and "retained" in children[-1].text
    assert parents[-1].reference_number == 1
