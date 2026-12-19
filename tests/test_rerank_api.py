import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from sc_rag.rerank import DashScopeReranker, configured_reranker
from sc_rag.answering import build_qdrant_hybrid_retriever


class RerankApiTests(unittest.TestCase):
    def test_rejects_embedded_header_characters_without_leaking_key(self):
        for key in ['secret\nheader', 'secret\rheader', 'secret\x00header', '密钥']:
            with self.subTest(key=key), self.assertRaises(ValueError) as caught:
                DashScopeReranker('https://dashscope.aliyuncs.com', key, 'qwen3-rerank')
            self.assertNotIn(key, str(caught.exception))

    def test_transport_value_error_is_sanitized(self):
        with patch('urllib.request.OpenerDirector.open', side_effect=ValueError('Authorization: Bearer secret')):
            with self.assertRaises(RuntimeError) as caught:
                self.client().score('query', ['first'])
        self.assertNotIn('secret', str(caught.exception))

    def test_redirect_handler_never_forwards_credentials(self):
        from sc_rag.rerank import NoRedirectHandler
        request = urllib.request.Request('https://dashscope.aliyuncs.com', headers={'Authorization': 'Bearer secret'})
        for destination in ['http://example.com', 'https://example.com', 'https://dashscope.aliyuncs.com/other']:
            with self.subTest(destination=destination):
                self.assertIsNone(NoRedirectHandler().redirect_request(request, None, 302, 'Found', {}, destination))

    def test_qdrant_builder_preserves_reranker_and_candidate_limit(self):
        reranker = self.client()
        with patch('sc_rag.answering.BM25Index.from_jsonl'), patch('sc_rag.answering.create_embedder'):
            with patch('qdrant_client.QdrantClient'), patch('sc_rag.qdrant_store.QdrantDenseIndex'):
                retriever = build_qdrant_hybrid_retriever(qdrant_url='http://localhost:6333', reranker=reranker, rerank_k=20)
        self.assertIs(retriever.reranker, reranker)
        self.assertEqual(retriever.rerank_k, 20)
        self.assertEqual(retriever.name, 'hybrid_rrf_qdrant_reranked')

    def client(self):
        return DashScopeReranker('https://dashscope.aliyuncs.com/compatible-mode/v1', 'secret', 'qwen3-rerank')

    def test_sorted_response_is_mapped_to_input_order(self):
        response = {'output': {'results': [{'index': 1, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': 0.1}]}}
        with patch('urllib.request.OpenerDirector.open', return_value=io.BytesIO(json.dumps(response).encode())) as request:
            self.assertEqual(self.client().score('query', ['first', 'second']), [0.1, 0.9])
        sent = request.call_args.args[0]
        self.assertEqual(sent.full_url, 'https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank')
        payload = json.loads(sent.data)
        self.assertEqual(payload['input'], {'query': 'query', 'documents': ['first', 'second']})
        self.assertEqual(payload['parameters']['top_n'], 2)
        self.assertFalse(payload['parameters']['return_documents'])
        self.assertEqual(request.call_args.kwargs['timeout'], 30)

    def test_invalid_responses_fail_closed(self):
        bad_results = [[], [{'index': 0, 'relevance_score': 0.1}] * 2,
                       [{'index': 2, 'relevance_score': 0.1}, {'index': 0, 'relevance_score': 0.2}],
                       [{'index': 0, 'relevance_score': float('nan')}, {'index': 1, 'relevance_score': 0.2}],
                       [{'index': False, 'relevance_score': 0.1}, {'index': 1, 'relevance_score': 0.2}],
                       [{'index': 0, 'relevance_score': 'secret'}, {'index': 1, 'relevance_score': 0.2}]]
        for rows in bad_results:
            with self.subTest(rows=rows), patch('urllib.request.OpenerDirector.open', return_value=io.BytesIO(json.dumps({'output': {'results': rows}}).encode())):
                with self.assertRaises(ValueError):
                    self.client().score('query', ['first', 'second'])

    def test_http_errors_do_not_leak_response_or_credentials(self):
        error = urllib.error.HTTPError('url', 401, 'secret', {}, io.BytesIO(b'secret'))
        with patch('urllib.request.OpenerDirector.open', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401') as caught:
                self.client().score('query', ['first'])
        self.assertNotIn('secret', str(caught.exception))

    def test_empty_candidates_do_not_call_api(self):
        with patch('urllib.request.OpenerDirector.open') as request:
            self.assertEqual(self.client().score('query', []), [])
            request.assert_not_called()

    def test_safe_environment_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(configured_reranker())
        values = {'SC_RAG_RERANK_PROVIDER': 'dashscope', 'EMBED_BASE_URL': 'https://dashscope.aliyuncs.com/compatible-mode/v1', 'EMBED_API_KEY': 'secret'}
        with patch.dict(os.environ, values, clear=True):
            self.assertEqual(configured_reranker().model_name, 'qwen3-rerank')
            with patch.dict(os.environ, {'RERANK_BASE_URL': 'https://other.cn-beijing.maas.aliyuncs.com'}):
                with self.assertRaises(ValueError):
                    configured_reranker()
        with patch.dict(os.environ, {'SC_RAG_RERANK_PROVIDER': 'typo'}, clear=True):
            with self.assertRaises(ValueError):
                configured_reranker()

    def test_invalid_endpoint_and_timeout(self):
        for endpoint in ['http://dashscope.aliyuncs.com', 'https://example.com', 'https://name:secret@dashscope.aliyuncs.com']:
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                DashScopeReranker(endpoint, 'secret', 'qwen3-rerank')
        with self.assertRaises(ValueError):
            DashScopeReranker('https://dashscope.aliyuncs.com', 'secret', 'qwen3-rerank', timeout=-1)
