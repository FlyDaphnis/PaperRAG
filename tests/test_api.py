import unittest
import os
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from sc_rag.api import app, get_answer_service, ready


class ApiContractTests(unittest.TestCase):
    def test_configured_reranker_is_passed_to_qdrant_builder(self):
        environment = {'SC_RAG_QDRANT_URL': 'http://localhost:6333', 'SC_RAG_RERANK_K': '20'}
        with patch.dict(os.environ, environment):
            with patch('sc_rag.api.configured_reranker') as factory, patch('sc_rag.api.build_qdrant_hybrid_retriever') as builder:
                with patch('sc_rag.api.OpenAICompatibleChatClient.from_env'), patch('sc_rag.api.load_known_aliases', return_value=[]):
                    get_answer_service()
                    self.assertIs(builder.call_args.kwargs['reranker'], factory.return_value)
                    self.assertEqual(builder.call_args.kwargs['rerank_k'], 20)

    def test_reranked_ready_still_checks_qdrant(self):
        service = MagicMock()
        service.retriever.name = 'hybrid_rrf_qdrant_reranked'
        service.retriever.reranker.model_name = 'qwen3-rerank'
        with patch('sc_rag.api.get_answer_service', return_value=service):
            result = ready()
            service.retriever.dense.check_ready.assert_called_once()
            self.assertEqual(result['reranker'], 'qwen3-rerank')

    def tearDown(self):
        get_answer_service.cache_clear()

    def test_ready_reports_qdrant_and_checks_live_service(self):
        service = MagicMock()
        service.retriever.name = "hybrid_rrf_qdrant"
        with patch("sc_rag.api.get_answer_service", return_value=service):
            self.assertEqual(ready()["retriever"], "hybrid_rrf_qdrant")
            service.retriever.dense.check_ready.assert_called_once()
            service.retriever.dense.check_ready.side_effect = RuntimeError("offline")
            with self.assertRaises(HTTPException) as error:
                ready()
            self.assertEqual(error.exception.status_code, 503)

    def test_configured_qdrant_failure_never_falls_back(self):
        with patch.dict(os.environ, {"SC_RAG_QDRANT_URL": "http://localhost:1"}):
            with patch("sc_rag.api.build_qdrant_hybrid_retriever", side_effect=RuntimeError("offline")):
                with patch("sc_rag.api.get_index") as fallback:
                    with self.assertRaises(HTTPException) as error:
                        ready()
                    self.assertEqual(error.exception.status_code, 503)
                    fallback.assert_not_called()

    def test_expected_routes_are_registered(self) -> None:
        routes = set(app.openapi()['paths']) | {getattr(route, 'path', '') for route in app.routes}
        self.assertTrue({"/", "/docs", "/health", "/ready", "/search", "/answer", "/literature-review"} <= routes)
