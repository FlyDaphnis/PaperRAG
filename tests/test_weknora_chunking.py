import unittest

from sc_rag.parent_child import build_document_chunks, build_page_chunks, validate_parents
from sc_rag.search import BM25Index
from sc_rag.answering import ContextBudget, select_evidence, split_evidence_spans


class WeKnoraChunkingTests(unittest.TestCase):
    def test_defaults_and_overlap_are_character_based(self):
        parents, children = build_page_chunks("中" * 9000, "p", "P", "Title", 1)
        self.assertEqual(len(parents[0].text), 4096)
        first_children = [child for child in children if child.parent_id == parents[0].parent_id]
        self.assertEqual(len(first_children[0].text), 384)
        self.assertEqual(first_children[1].parent_start, 384 - 76)

    def test_custom_child_overlap_is_always_twenty_percent(self):
        parents, children = build_page_chunks("x" * 9000, "p", "P", "Title", 1,
                                               chunk_overlap=123, child_chars=640)
        first_children = [child for child in children if child.parent_id == parents[0].parent_id]
        self.assertEqual(first_children[1].parent_start, 640 - 128)
        self.assertEqual(parents[1].text, "x" * 4096)
        self.assertIn(":3973:", parents[1].parent_id)

    def test_cross_page_context_produces_page_exact_spans(self):
        parents, children = build_document_chunks([(1, "A" * 1600), (2, "B" * 1600)], "p", "P", "Title")
        self.assertEqual(len(parents), 1)
        self.assertEqual([span.page for span in parents[0].page_spans], [1, 2])
        index = BM25Index(children, parents={parent.parent_id: parent for parent in parents})
        from sc_rag.models import SearchHit
        hit = index.attach_parent(SearchHit(**children[-1].model_dump(), score=1, rank=1))
        evidence = select_evidence([hit], ContextBudget())
        self.assertEqual(evidence[0].text, parents[0].text)
        spans = split_evidence_spans(evidence)
        self.assertEqual(len({span.span_id for span in spans}), len(spans))
        self.assertEqual({span.hit.page for span in spans}, {1, 2})
        for span in spans:
            self.assertEqual(set(span.text), {"A" if span.hit.page == 1 else "B"})
        clipped = select_evidence([hit], ContextBudget(max_total_chars=600))
        self.assertLessEqual(len(clipped[0].text), 600)
        self.assertTrue(all(span.hit.page == 2 for span in split_evidence_spans(clipped)))

    def test_parent_size_range_and_step(self):
        for size in (511, 513, 8193):
            with self.subTest(size=size), self.assertRaises(ValueError):
                build_page_chunks("text", "p", "P", "Title", 1, parent_chars=size)

    def test_page_map_tampering_rejected(self):
        parents, children = build_document_chunks([(1, "A" * 1000), (2, "B" * 1000)], "p", "P", "Title")
        parents[0].page_spans[1].page = 99
        with self.assertRaises(ValueError):
            validate_parents({parent.parent_id: parent for parent in parents}, children)
