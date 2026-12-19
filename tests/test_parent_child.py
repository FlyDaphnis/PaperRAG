import tempfile
import unittest
import json
from unittest.mock import patch
from pathlib import Path

from sc_rag.parent_child import build_page_chunks, load_parents
from sc_rag.ingest import write_jsonl
from sc_rag.search import BM25Index
from sc_rag.answering import ContextBudget, select_evidence, split_evidence_spans
from sc_rag.ingest import main as ingest_main
from sc_rag.literature_review import citation_for_span
from sc_rag.answering import GroundedAnswerService
from sc_rag.hybrid import HybridRetriever, apply_paper_diversity
from sc_rag.qdrant_store import index_chunks, QdrantDenseIndex
from qdrant_client import QdrantClient
import numpy as np
import fitz


class ParentChildTests(unittest.TestCase):
    def test_sibling_children_do_not_exhaust_parent_or_paper_quota(self):
        from sc_rag.models import SearchHit
        parents, children = self.page("alpha " * 100)
        first = [child for child in children if child.parent_id == parents[0].parent_id][:2]
        second = next(child for child in children if child.parent_id == parents[1].parent_id)
        ranked = [SearchHit(**child.model_dump(), score=10 - rank, rank=rank)
                  for rank, child in enumerate([*first, second], 1)]
        selected = apply_paper_diversity(ranked, limit=2, max_per_paper=2)
        self.assertEqual([hit.parent_id for hit in selected], [parents[0].parent_id, parents[1].parent_id])
        self.assertEqual(selected[0].matched_child_ids, [child.chunk_id for child in first])
        index = BM25Index(children, parents={parent.parent_id: parent for parent in parents})
        evidence = select_evidence([index.attach_parent(hit) for hit in selected], ContextBudget())
        self.assertEqual(len(evidence), 1)
        self.assertEqual(len(evidence[0].hit.redundant_sources), 1)
        self.assertEqual(evidence[0].hit.matched_child_ids, [child.chunk_id for child in first])

    def page(self, text=None):
        return build_page_chunks(text or ("alpha beta gamma. " * 60), "paper", "P", "Title", 3,
                                 parent_chars=512, chunk_overlap=30, child_chars=64)

    def test_bounded_deterministic_exact_offsets(self):
        parents, children = self.page("x" * 1000)
        self.assertEqual((parents, children), self.page("x" * 1000))
        self.assertTrue(all(len(parent.text) <= 512 for parent in parents))
        self.assertTrue(all(len(child.text) <= 64 for child in children))
        by_id = {parent.parent_id: parent for parent in parents}
        for child in children:
            parent = by_id[child.parent_id]
            self.assertEqual(child.text, parent.text[child.parent_start:child.parent_end])
            self.assertEqual(child.page, parent.page)
            self.assertEqual(child.page, 3)
        self.assertEqual(len({child.chunk_id for child in children}), len(children))

    def test_invalid_window_and_empty_page(self):
        self.assertEqual(self.page("   "), ([], []))
        with self.assertRaises(ValueError):
            build_page_chunks("abc", "p", "P", "T", 1, child_chars=10)

    def test_sidecar_validation(self):
        parents, children = self.page()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "chunks.jsonl", children)
            with self.assertRaises(ValueError):
                BM25Index.from_jsonl(root / "chunks.jsonl")
            write_jsonl(root / "parents.jsonl", parents)
            loaded = load_parents(root / "parents.jsonl", children)
            self.assertEqual(len(loaded), len(parents))
            self.assertIsNotNone(BM25Index.from_jsonl(root / "chunks.jsonl").search("alpha", 1).hits[0].parent_context)
            parents[0].text = "tampered"
            write_jsonl(root / "parents.jsonl", parents)
            with self.assertRaises(ValueError):
                load_parents(root / "parents.jsonl", children)

    def test_parent_dedup_and_budget_keeps_tail_hit(self):
        parents, children = self.page("prefix " * 20 + "tailneedle " * 8)
        index = BM25Index(children, parents={parent.parent_id: parent for parent in parents})
        hits = index.search("tailneedle", 8).hits
        evidence = select_evidence(hits, ContextBudget(max_chunks=5, max_chars_per_chunk=80, max_total_chars=160))
        self.assertLessEqual(sum(len(item.text) for item in evidence), 160)
        self.assertIn("tailneedle", evidence[0].text)
        self.assertEqual(len({item.hit.chunk_id for item in evidence}), len(evidence))
        for item in evidence:
            self.assertTrue(item.hit.matched_child_ids)
            parent = next(parent for parent in parents if parent.parent_id == item.hit.chunk_id)
            self.assertIn(item.text, parent.text)
        for span in split_evidence_spans(evidence):
            self.assertEqual(span.hit.page, 3)
            self.assertTrue(citation_for_span(span).matched_child_ids)

    def test_pdf_ingest_writes_parents_and_legacy_still_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with fitz.open() as document:
                for page_number in range(2):
                    page = document.new_page()
                    page.insert_text((72, 72), f"alpha evidence on page {page_number + 1}")
                document.save(root / "paper.pdf")
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({"paper_id": "p", "alias": "P", "title": "Title", "relative_path": "paper.pdf"}) + "\n")
            arguments = ["ingest", "--manifest", str(manifest), "--repo-root", str(root),
                         "--output", str(root / "chunks.jsonl")]
            with patch("sys.argv", arguments):
                ingest_main()
            index = BM25Index.from_jsonl(root / "chunks.jsonl")
            self.assertEqual(len(index.parents), 1)
            self.assertEqual({span.page for chunk in index.chunks for span in chunk.page_spans}, {1, 2})
            self.assertTrue(all(chunk.parent_id for chunk in index.chunks))
            with patch("sys.argv", arguments + ["--chunking", "legacy"]):
                ingest_main()
            self.assertFalse(BM25Index.from_jsonl(root / "chunks.jsonl").parents)

    def test_invalid_lineage_rejected(self):
        parents, children = self.page()
        parent_map = {parent.parent_id: parent for parent in parents}
        from sc_rag.parent_child import validate_parents
        for field, value in (("page", 9), ("paper_id", "other"), ("parent_checksum", "bad"),
                             ("text", "X" * len(children[0].text))):
            changed = [children[0].model_copy(update={field: value}), *children[1:]]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_parents(parent_map, changed)
        with self.assertRaises(ValueError):
            validate_parents(parent_map, children + [children[0]])

    def test_legacy_qdrant_manifest_unchanged(self):
        import hashlib
        from sc_rag.models import Chunk
        from sc_rag.qdrant_store import manifest
        record = {"chunk_id": "a", "paper_id": "p", "alias": "P", "title": "T", "page": 1, "text": "text"}
        expected = hashlib.sha256(json.dumps([record], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(manifest([Chunk(**record)], type("Embedder", (), {"model_name": "fixture"})())["chunks_sha256"], expected)

    def test_qdrant_hybrid_expands_only_after_retrieval_and_cites_parent(self):
        parents, children = self.page("background " * 10 + "alpha result. " * 6)

        class Embedder:
            model_name = "fixture"
            def encode(self, texts, **kwargs):
                return np.asarray([[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts])

        class Chat:
            model_name = "fixture"
            def complete(self, system, user):
                return json.dumps({"evidence_sufficiency": "sufficient", "confidence": 0.9,
                                   "claims": [{"text": "alpha result", "citations": [{"span_id": "E1.S1"}]}],
                                   "missing_information": [], "reason": "supported"})

        client = QdrantClient(":memory:")
        try:
            index_chunks(children, Embedder(), client, "test")
            bm25 = BM25Index(children, parents={parent.parent_id: parent for parent in parents})
            retriever = HybridRetriever(bm25, QdrantDenseIndex(children, Embedder(), client, "test"))
            hits = retriever.search("alpha", 8).hits
            self.assertTrue(all(hit.chunk_id in {child.chunk_id for child in children} for hit in hits))
            self.assertTrue(all(len(hit.text) <= 70 for hit in hits))
            response = GroundedAnswerService(retriever, Chat()).answer("alpha result")
            self.assertEqual(response.status.value, "answered")
            citation = response.claims[0].citations[0]
            parent = next(parent for parent in parents if parent.parent_id == citation.chunk_id)
            self.assertIn(citation.excerpt, parent.text)
            self.assertEqual(citation.page, parent.page)
            self.assertTrue(citation.matched_child_ids)
            self.assertIn("expand_parent_context", [step.action for step in response.agent_trace.steps])
        finally:
            client.close()
