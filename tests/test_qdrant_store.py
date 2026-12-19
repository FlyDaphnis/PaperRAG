import unittest
from unittest.mock import patch

import numpy as np
from qdrant_client import QdrantClient, models

from sc_rag.models import Chunk
from sc_rag.qdrant_store import QdrantDenseIndex, index_chunks, point_id


class Embedder:
    model_name = "test-model"

    def encode(self, texts, *, show_progress=False):
        return np.asarray([[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts])


class QdrantTests(unittest.TestCase):
    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.chunks = [Chunk(chunk_id=name, paper_id=name, alias=name, title=name, page=1, text=text)
                       for name, text in (("a", "alpha"), ("b", "beta"), ("c", "alpha"))]
        self.embedder = Embedder()

    def tearDown(self):
        self.client.close()

    def build(self):
        return index_chunks(self.chunks, self.embedder, self.client, "test", batch_size=2)

    def index(self):
        return QdrantDenseIndex(self.chunks, self.embedder, self.client, "test")

    def test_roundtrip_and_idempotence(self):
        self.build()
        self.build()
        self.assertEqual(self.client.count("test", exact=True).count, 3)
        self.assertNotEqual(point_id("a"), point_id("b"))
        hits = self.index().search("alpha", 3).hits
        self.assertEqual([hit.chunk_id for hit in hits], ["a", "c", "b"])
        self.assertEqual(hits[0].text, "alpha")
        self.assertEqual(hits[0].dense_rank, 1)
        self.assertAlmostEqual(hits[0].score, 1.0)
        self.assertNotIn("text", self.client.retrieve("test", [point_id("a")])[0].payload)

    def test_changed_corpus_and_model_rejected_without_overwrite(self):
        self.build()
        self.chunks[0].text = "changed"
        with self.assertRaises(ValueError):
            self.build()
        with self.assertRaises(ValueError):
            self.index()
        self.chunks[0].text = "alpha"
        self.embedder.model_name = "different"
        with self.assertRaises(ValueError):
            self.index()

    def test_scope_precedes_dense_and_lexical_top_k(self):
        from sc_rag.hybrid import HybridRetriever
        from sc_rag.search import BM25Index

        self.build()
        scope = frozenset({"b"})
        dense = self.index()
        lexical = BM25Index(self.chunks)
        self.assertEqual(lexical.search("alpha", 1, paper_ids=scope).hits, [])
        self.assertEqual(dense.search("alpha", 1, paper_ids=scope).hits[0].paper_id, "b")
        self.assertEqual(dense.search("alpha", 1, paper_ids=frozenset()).hits, [])
        hybrid = HybridRetriever(lexical, dense, candidate_k=1)
        self.assertEqual([h.paper_id for h in hybrid.search("alpha", 1, paper_ids=scope).hits], ["b"])

    def test_partial_index_rejected_and_retry_recovers(self):
        self.build()
        self.client.delete("test", models.PointIdsList(points=[point_id("a")]), wait=True)
        with self.assertRaises(ValueError):
            self.index()
        self.build()
        self.assertEqual(len(self.index().search("alpha", 10).hits), 3)

    def test_unknown_payload_rejected(self):
        self.build()
        self.client.set_payload("test", {"chunk_id": "unknown"}, [point_id("a")])
        with self.assertRaises(ValueError):
            self.index().search("alpha", 3)

    def test_invalid_vectors_and_empty_input_do_not_create_collection(self):
        with self.assertRaises(ValueError):
            index_chunks([], self.embedder, self.client, "test")
        with patch.object(self.embedder, "encode", return_value=np.zeros((3, 2))):
            with self.assertRaises(ValueError):
                self.build()
        self.assertFalse(self.client.collection_exists("test"))

    def test_unavailable_service_is_runtime_error(self):
        self.build()
        index = self.index()
        from qdrant_client.http.exceptions import ResponseHandlingException
        with patch.object(self.client, "get_collection", side_effect=ResponseHandlingException(OSError("offline"))):
            with self.assertRaises(RuntimeError):
                index.check_ready()
