import json
import os
import tempfile
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from sc_rag import api
from sc_rag.dense import DenseIndex
from sc_rag.models import Chunk
from sc_rag.qdrant_store import QdrantDenseIndex, index_chunks
from sc_rag.hybrid import HybridRetriever
from sc_rag.search import BM25Index
from sc_rag.parent_child import build_document_chunks
from sc_rag.ingest import write_jsonl


class FixtureEmbedder:
    model_name = "integration-fixture"

    def encode(self, texts, *, show_progress=False):
        return np.asarray([[1.0, 0.0] if "alpha" in text else [0.6, 0.8] for text in texts])


class FixtureChat:
    model_name = "fixture-chat"

    def __init__(self, span_id="E1.S1"):
        self.span_id = span_id

    def complete(self, system_prompt, user_prompt):
        return json.dumps({"evidence_sufficiency": "sufficient", "confidence": 0.9,
                           "claims": [{"text": "alpha evidence", "citations": [{"span_id": self.span_id}]}],
                           "missing_information": [], "reason": "supported"})


@unittest.skipUnless(os.getenv("SC_RAG_TEST_QDRANT_URL"), "Set SC_RAG_TEST_QDRANT_URL for real-server tests")
class QdrantIntegrationTests(unittest.TestCase):
    def test_server_roundtrip_parity_and_api_citations(self):
        self.run_roundtrip(False)

    def test_parent_child_server_roundtrip_and_citations(self):
        self.run_roundtrip(True)

    def run_roundtrip(self, hierarchical):
        collection = "sc_rag_test_" + uuid.uuid4().hex
        url = os.environ["SC_RAG_TEST_QDRANT_URL"]
        chunks = [Chunk(chunk_id=name, paper_id=name, alias=name, title=name, page=1, text=text)
                  for name, text in (("a", "alpha evidence"), ("b", "beta evidence"))]
        embedder = FixtureEmbedder()
        parents = []
        if hierarchical:
            chunks = []
            for name, text in (("a", "alpha evidence"), ("b", "beta evidence")):
                page_parents, page_children = build_document_chunks([(1, "Introduction"), (2, text)], name, name, name)
                parents.extend(page_parents)
                chunks.extend(page_children)
        with closing(QdrantClient(url=url)) as client, tempfile.TemporaryDirectory() as directory:
            try:
                index_chunks(chunks, embedder, client, collection, batch_size=1)
                index_chunks(chunks, embedder, client, collection)
                self.assertEqual(client.count(collection, exact=True).count, 2)
                remote = QdrantDenseIndex(chunks, embedder, client, collection)
                local = DenseIndex(chunks, np.asarray([[1, 0], [0.6, 0.8]]), embedder)
                bm25 = BM25Index(chunks, parents={parent.parent_id: parent for parent in parents})
                remote_hits = HybridRetriever(bm25, remote).search("alpha", 2).hits
                local_hits = HybridRetriever(bm25, local).search("alpha", 2).hits
                self.assertEqual([hit.chunk_id for hit in remote_hits], [hit.chunk_id for hit in local_hits])
                path = Path(directory) / "chunks.jsonl"
                path.write_text("".join(chunk.model_dump_json() + "\n" for chunk in chunks))
                if hierarchical:
                    write_jsonl(path.with_name("parents.jsonl"), parents)
                environment = {"SC_RAG_INDEX": str(path), "SC_RAG_QDRANT_URL": url,
                               "SC_RAG_QDRANT_COLLECTION": collection}
                with patch.dict(os.environ, environment), patch("sc_rag.answering.create_embedder", return_value=embedder):
                    with patch.object(api.OpenAICompatibleChatClient, "from_env", return_value=FixtureChat("E1.S2" if hierarchical else "E1.S1")):
                        api.get_answer_service.cache_clear()
                        with TestClient(api.app) as http:
                            self.assertEqual(http.get("/ready").json()["retriever"], "hybrid_rrf_qdrant")
                            result = http.post("/answer", json={"question": "alpha evidence"})
                            self.assertEqual(result.status_code, 200)
                            self.assertEqual(result.json()["status"], "answered")
                            citation = result.json()["claims"][0]["citations"][0]
                            self.assertEqual(citation["chunk_id"], parents[0].parent_id if hierarchical else "a")
                            if hierarchical:
                                self.assertEqual(citation["matched_child_ids"], [chunks[0].chunk_id])
                            self.assertEqual(citation["excerpt"], "alpha evidence")
                            self.assertEqual(citation["page"], 2 if hierarchical else 1)
                            self.assertEqual(api.get_answer_service().retriever.search_alias("alpha", "a", 1).hits[0].alias, "a")
                            client.delete_collection(collection)
                            self.assertEqual(http.get("/ready").status_code, 503)
                        api.get_answer_service().retriever.dense.client.close()
            finally:
                api.get_answer_service.cache_clear()
                if client.collection_exists(collection):
                    client.delete_collection(collection)
