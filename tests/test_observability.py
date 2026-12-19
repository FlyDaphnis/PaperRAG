import contextvars
import io
import json
import os
import threading
import urllib.error
import time
import importlib.util
import subprocess
import sys
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from sc_rag import observability as telemetry


class FakeClient:
    def __init__(self, failure=None):
        self.records = []
        self.active = contextvars.ContextVar('test_observation', default=None)
        self.failure = failure

    @contextmanager
    def start_as_current_observation(self, **fields):
        if self.failure == 'enter':
            raise RuntimeError('secret transport failure')
        record = dict(fields, parent=self.active.get(), updates=[])
        self.records.append(record)
        token = self.active.set(record['name'])
        failure = self.failure

        class Handle:
            def update(self, **values):
                if failure == 'update':
                    raise RuntimeError('secret update failure')
                record['updates'].append(values)

        try:
            yield Handle()
        finally:
            self.active.reset(token)
            if failure == 'exit':
                raise RuntimeError('secret exit failure')


class ObservabilityTests(unittest.TestCase):
    def test_execution_context_inherits_and_resets_ids(self):
        client = FakeClient()
        with patch.object(telemetry, '_get_client', return_value=client):
            with telemetry.execution_context(session_id='session', run_id='run', job_id='job', index_version='version'):
                with telemetry.observation('answer'):
                    with telemetry.observation('retrieval', metadata={'count': 2}):
                        pass
            with telemetry.observation('unrelated'):
                pass
        for record in client.records[:2]:
            self.assertEqual(record['metadata']['run_id'], 'run')
            self.assertEqual(record['metadata']['session_id'], 'session')
        self.assertNotIn('metadata', client.records[-1])

    def test_local_backends_have_spans_without_vector_output(self):
        import numpy as np
        from unittest.mock import MagicMock
        from sc_rag.dense import SentenceTransformerEmbedder, DenseIndex
        from sc_rag.hybrid import CrossEncoderReranker
        from sc_rag.models import Chunk
        embedder = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
        embedder.model_name = 'local-embedder'
        embedder.model = MagicMock()
        embedder.model.encode.return_value = np.array([[0.6, 0.8]])
        reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        reranker.model_name = 'local-reranker'
        reranker.model = MagicMock()
        reranker.model.predict.return_value = [0.9]
        chunk = Chunk(chunk_id='one', paper_id='paper', alias='Paper', title='Title', page=1, text='evidence')
        index = DenseIndex([chunk], np.array([[0.6, 0.8]]), embedder)
        client = FakeClient()
        with patch.object(telemetry, '_get_client', return_value=client):
            index.search('question', 1)
            reranker.score('question', ['evidence'])
        names = {record['name'] for record in client.records}
        self.assertTrue({'embedding', 'local_vector_search', 'rerank'} <= names)
        self.assertNotIn('[0.6, 0.8]', json.dumps(client.records))

    @unittest.skipUnless(importlib.util.find_spec('langfuse'), 'Optional Langfuse SDK not installed')
    def test_sdk_shutdown_does_not_reblock_at_process_exit(self):
        code = '''
import time
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from sc_rag import observability as telemetry
class SlowExporter(SpanExporter):
    def export(self, spans):
        time.sleep(60)
        return SpanExportResult.SUCCESS
    def shutdown(self):
        pass
client = Langfuse(public_key='pk-lf-exit-test', secret_key='sk-lf-exit-test',
    base_url='https://example.invalid', tracer_provider=TracerProvider(shutdown_on_exit=False),
    span_exporter=SlowExporter())
telemetry._client = client
with client.start_as_current_observation(name='exit-test'):
    pass
telemetry.shutdown_observability(timeout=0.05)
'''
        completed = subprocess.run([sys.executable, '-c', code], capture_output=True, timeout=6)
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())

    @unittest.skipUnless(importlib.util.find_spec('langfuse'), 'Optional Langfuse SDK not installed')
    def test_real_sdk_exports_nested_usage_without_network(self):
        from langfuse import Langfuse
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        exporter = InMemorySpanExporter()
        client = Langfuse(public_key='pk-lf-unit-test', secret_key='sk-lf-unit-test',
                          base_url='https://example.invalid', tracer_provider=TracerProvider(), span_exporter=exporter)
        try:
            with patch.object(telemetry, '_get_client', return_value=client):
                with telemetry.observation('answer', input='question'):
                    with telemetry.observation('model_attempt', kind='generation', model='fake'):
                        telemetry.record_usage({'prompt_tokens': 7, 'completion_tokens': 3})
                        telemetry.update_current(output='answer')
            client.flush()
            spans = {span.name: span for span in exporter.get_finished_spans()}
            root, generation = spans['answer'], spans['model_attempt']
            self.assertEqual(root.context.trace_id, generation.context.trace_id)
            self.assertEqual(root.context.span_id, generation.parent.span_id)
            self.assertEqual(json.loads(generation.attributes['langfuse.observation.usage_details']), {'input': 7, 'output': 3})
            barrier = threading.Barrier(2)

            def run(label):
                with telemetry.observation(label):
                    barrier.wait(timeout=3)
                    try:
                        with telemetry.observation(label + '-failed'):
                            raise ValueError('sensitive error')
                    except ValueError:
                        pass
                    with telemetry.observation(label + '-next'):
                        pass

            with patch.object(telemetry, '_get_client', return_value=client):
                threads = [threading.Thread(target=run, args=(label,)) for label in ('first', 'second')]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=5)
            client.flush()
            spans = {span.name: span for span in exporter.get_finished_spans()}
            self.assertNotEqual(spans['first'].context.trace_id, spans['second'].context.trace_id)
            for label in ('first', 'second'):
                for suffix in ('-failed', '-next'):
                    self.assertEqual(spans[label].context.span_id, spans[label + suffix].parent.span_id)
                    self.assertEqual(spans[label].context.trace_id, spans[label + suffix].context.trace_id)
            self.assertNotIn('sensitive error', str([dict(span.attributes) for span in spans.values()]))
        finally:
            client.shutdown()

    def test_metadata_only_retains_final_status_and_candidate_count(self):
        from test_answering import FakeRetriever, FakeClient as Chat
        from sc_rag.answering import GroundedAnswerService
        client = FakeClient()
        with patch.dict(os.environ, {'SC_RAG_LANGFUSE_CAPTURE_CONTENT': 'false'}), \
                patch.object(telemetry, '_get_client', return_value=client):
            GroundedAnswerService(FakeRetriever([]), Chat('unused')).answer('private-question')
        serialized = json.dumps(client.records)
        self.assertNotIn('private-question', serialized)
        self.assertIn('"status": "abstained"', serialized)
        self.assertIn('"candidate_chunks": 0', serialized)

    def test_repair_is_a_separate_stage_and_final_status_is_recorded(self):
        from test_answering import FakeRetriever, SequencedFakeClient, hit
        from sc_rag.answering import GroundedAnswerService
        repaired = {'evidence_sufficiency': 'sufficient', 'confidence': 0.9,
                    'claims': [{'text': 'supported', 'citations': [{'span_id': 'E1.S1'}]}],
                    'missing_information': [], 'reason': 'valid after repair'}
        client = FakeClient()
        with patch.object(telemetry, '_get_client', return_value=client):
            response = GroundedAnswerService(FakeRetriever([hit()]), SequencedFakeClient(['bad json', repaired])).answer('question')
        self.assertEqual(response.status.value, 'answered')
        names = [record['name'] for record in client.records]
        for name in ('answer', 'classify', 'generate', 'repair', 'validate', 'finalize'):
            self.assertIn(name, names)
        self.assertIn('"status": "answered"', json.dumps(client.records[0]))

    def test_retry_and_missing_usage(self):
        from sc_rag.answering import OpenAICompatibleChatClient
        client = FakeClient()
        body = {'choices': [{'message': {'content': 'answer'}}]}
        chat = OpenAICompatibleChatClient('https://example.test/v1', 'private-key', 'test-model')
        error = urllib.error.HTTPError('https://example.test', 500, 'private-error', {}, None)
        with patch.object(telemetry, '_get_client', return_value=client), \
                patch.dict(os.environ, {'SC_RAG_LLM_BACKOFF_SECONDS': '0'}), \
                patch('urllib.request.urlopen', side_effect=[error, io.BytesIO(json.dumps(body).encode())]):
            self.assertEqual(chat.complete('system', 'question'), 'answer')
        attempts = [record for record in client.records if record['name'] == 'model_attempt']
        self.assertEqual(len(attempts), 2)
        serialized = json.dumps(attempts)
        self.assertNotIn('usage_details', serialized)
        self.assertNotIn('private-error', serialized)
        self.assertIn('HTTPError', serialized)

    def test_embedding_records_usage_but_never_vectors(self):
        from sc_rag.dense import OpenAICompatibleEmbedder
        client = FakeClient()
        body = {'data': [{'index': 0, 'embedding': [0.6, 0.8]}], 'usage': {'total_tokens': 5}}
        with patch.object(telemetry, '_get_client', return_value=client), \
                patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(body).encode())):
            result = OpenAICompatibleEmbedder('https://example.test/v1', 'private-key', 'test').encode(['query'])
        self.assertEqual(result.shape, (1, 2))
        serialized = json.dumps(client.records)
        self.assertIn('"total": 5', serialized)
        self.assertNotIn('[0.6, 0.8]', serialized)

    def test_shutdown_is_bounded_and_api_calls_it(self):
        from fastapi.testclient import TestClient
        from sc_rag.api import app
        started = threading.Event()
        release = threading.Event()

        class SlowClient:
            def shutdown(self):
                started.set()
                release.wait(3)

        with patch.object(telemetry, '_client', SlowClient()):
            before = time.monotonic()
            telemetry.shutdown_observability(timeout=0.01)
            self.assertLess(time.monotonic() - before, 1)
            release.set()
        with patch('sc_rag.api.shutdown_observability') as shutdown:
            with TestClient(app):
                pass
            shutdown.assert_called_once()

    def setUp(self):
        self.env = patch.dict(os.environ, {'SC_RAG_LANGFUSE_ENABLED': 'true',
                                          'SC_RAG_LANGFUSE_CAPTURE_CONTENT': 'true'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_disabled_does_not_initialize(self):
        with patch.dict(os.environ, {'SC_RAG_LANGFUSE_ENABLED': 'false'}), \
                patch.object(telemetry, '_get_client') as factory:
            with telemetry.observation('answer') as span:
                span.update(output='answer')
        factory.assert_not_called()

    def test_reporting_failures_do_not_change_success_or_original_error(self):
        for failure in ('enter', 'update', 'exit'):
            with self.subTest(failure=failure), patch.object(telemetry, '_get_client', return_value=FakeClient(failure)):
                with telemetry.observation('answer') as span:
                    span.update(output='answer')
                original = ValueError('private business error')
                with self.assertRaises(ValueError) as caught:
                    with telemetry.observation('answer'):
                        raise original
                self.assertIs(caught.exception, original)

    def test_initialization_failure_is_safe(self):
        with patch.object(telemetry, '_get_client', side_effect=RuntimeError('private')):
            with telemetry.observation('answer'):
                pass

    def test_capture_and_metadata_only(self):
        for capture in ('true', 'false'):
            client = FakeClient()
            with patch.dict(os.environ, {'SC_RAG_LANGFUSE_CAPTURE_CONTENT': capture,
                                        'SC_RAG_LLM_API_KEY': 'private-key-123'}), \
                    patch.object(telemetry, '_get_client', return_value=client):
                with telemetry.observation('answer', input={'question': 'question private-key-123',
                                                          'Authorization': 'Bearer secret'}) as span:
                    span.update(output='answer', metadata={'count': 2})
            serialized = json.dumps(client.records)
            self.assertNotIn('private-key-123', serialized)
            self.assertNotIn('Bearer secret', serialized)
            self.assertEqual('question' in serialized, capture == 'true')
            self.assertEqual('"output"' in serialized, capture == 'true')
            self.assertIn('"count": 2', serialized)

    def test_error_records_type_not_message(self):
        client = FakeClient()
        with patch.object(telemetry, '_get_client', return_value=client):
            with self.assertRaises(ValueError):
                with telemetry.observation('answer'):
                    raise ValueError('private-error-text')
        self.assertNotIn('private-error-text', json.dumps(client.records))
        self.assertIn('ValueError', json.dumps(client.records))

    def test_concurrent_answers_have_separate_roots(self):
        from sc_rag.answering import GroundedAnswerService
        from sc_rag.models import SearchResponse
        barrier = threading.Barrier(2)
        client = FakeClient()

        class Retriever:
            def search(self, query, limit):
                barrier.wait(timeout=5)
                with telemetry.observation('test_retrieve'):
                    return SearchResponse(query=query, expanded_query=query, hits=[])

        class Chat:
            model_name = 'fake'

        responses = []
        service = GroundedAnswerService(Retriever(), Chat())
        with patch.object(telemetry, '_get_client', return_value=client):
            threads = [threading.Thread(target=lambda: responses.append(service.answer('test'))) for index in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
        self.assertEqual(len(responses), 2)
        roots = [record for record in client.records if record['name'] == 'answer']
        self.assertEqual(len(roots), 2)
        self.assertTrue(all(record['parent'] is None for record in roots))
        self.assertTrue(all(record['parent'] is not None for record in client.records if record['name'] == 'test_retrieve'))

    def test_chat_records_usage_without_changing_return(self):
        from sc_rag.answering import OpenAICompatibleChatClient
        client = FakeClient()
        body = {'choices': [{'message': {'content': 'answer'}}],
                'usage': {'prompt_tokens': 7, 'completion_tokens': 3, 'total_tokens': 10}}
        chat = OpenAICompatibleChatClient('https://example.test/v1', 'secret-key', 'test-model')
        with patch.object(telemetry, '_get_client', return_value=client), \
                patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(body).encode())):
            self.assertEqual(chat.complete('system', 'question'), 'answer')
        generations = [record for record in client.records if record['as_type'] == 'generation']
        self.assertEqual(len(generations), 1)
        self.assertEqual(generations[0]['model'], 'test-model')
        self.assertIn('"input": 7', json.dumps(generations))
        self.assertNotIn('secret-key', json.dumps(generations))
