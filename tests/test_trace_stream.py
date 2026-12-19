import asyncio
import io
import importlib.util
import http.client
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from sc_rag.api import app
from sc_rag.answering import GroundedAnswerService
from sc_rag.models import AgentStep, SearchResponse
from sc_rag.events import answer_events, read_sse, stream_answer


class TraceStreamTests(unittest.TestCase):
    def test_truncated_http_stream_is_reported_as_interruption(self):
        class BrokenResponse(io.BytesIO):
            def __iter__(self):
                yield b'event: step\n'
                yield b'data: {"action":"generate","status":"started"}\n'
                yield b'\n'
                raise http.client.IncompleteRead(b'partial')

        with patch('urllib.request.urlopen', return_value=BrokenResponse()):
            events = stream_answer('http://localhost:8000', {'question': 'test'})
            self.assertEqual(next(events)[0], 'step')
            with self.assertRaisesRegex(RuntimeError, '中断'):
                next(events)

    @unittest.skipUnless(importlib.util.find_spec('streamlit'), 'Optional UI dependency not installed')
    def test_ui_displays_received_steps_and_final_answer(self):
        from streamlit.testing.v1 import AppTest
        events = [
            ('step', {'action': 'classify', 'status': 'succeeded', 'detail': 'mode=fundamentals'}),
            ('step', {'action': 'generate', 'status': 'started', 'detail': ''}),
            ('result', {'status': 'answered', 'confidence': 0.8, 'answer': '已校验的最终答案',
                        'evidence_aliases': ['Paper'], 'claims': []}),
        ]
        with patch('sc_rag.events.stream_answer', return_value=(event for event in events)):
            page = AppTest.from_file(str(Path(__file__).parents[1] / 'ui/app.py')).run()
            page.text_area[0].set_value('测试问题').run()
            page.button(key='answer').click().run()
        self.assertFalse(page.exception)
        self.assertTrue(any('classify · succeeded · mode=fundamentals' in block.value
                            and 'generate · started' in block.value for block in page.code))
        self.assertTrue(any(block.value == '已校验的最终答案' for block in page.markdown))

    @unittest.skipUnless(importlib.util.find_spec('streamlit'), 'Optional UI dependency not installed')
    def test_ui_keeps_progress_and_reports_interrupted_answer(self):
        from streamlit.testing.v1 import AppTest

        def events(*args):
            yield 'step', {'action': 'generate', 'status': 'started', 'detail': ''}
            raise RuntimeError('连接中断')

        with patch('sc_rag.events.stream_answer', side_effect=events):
            page = AppTest.from_file(str(Path(__file__).parents[1] / 'ui/app.py')).run()
            page.text_area[0].set_value('测试问题').run()
            page.button(key='answer').click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.error[0].value, '连接中断')
        self.assertTrue(any('generate · started' in block.value for block in page.code))

    def test_classify_is_emitted_before_retrieval(self):
        steps = []

        class Retriever:
            def search(self, query, limit):
                self_test.assertEqual(steps[0].action, 'classify')
                self_test.assertEqual(steps[0].detail, 'mode=fundamentals')
                return SearchResponse(query=query, expanded_query=query, hits=[])

        class Client:
            model_name = 'fixture'

        self_test = self
        result = GroundedAnswerService(Retriever(), Client()).answer('测试问题', on_step=steps.append)
        self.assertEqual(steps, result.agent_trace.steps)

    def test_event_arrives_while_answer_is_still_blocked(self):
        release = threading.Event()

        def work(emit):
            emit(AgentStep(action='classify', status='succeeded', detail='mode=fundamentals'))
            release.wait(5)
            raise RuntimeError('private-secret')

        async def check():
            events = answer_events(work)
            try:
                first = await asyncio.wait_for(anext(events), 1)
                self.assertIn('event: step', first)
                self.assertFalse(release.is_set())
                release.set()
                failure = await asyncio.wait_for(anext(events), 1)
                self.assertIn('event: error', failure)
                self.assertNotIn('private-secret', failure)
            finally:
                release.set()
                await events.aclose()

        asyncio.run(check())

    def test_sse_parser_handles_comments_multiline_and_chinese(self):
        content = ': heartbeat\r\n\r\nevent: step\r\ndata: {"action":"classify",\r\ndata: "detail":"中文"}\r\n\r\n'
        self.assertEqual(list(read_sse(io.BytesIO(content.encode()))), [('step', {'action': 'classify', 'detail': '中文'})])

    def test_client_detects_missing_final_result(self):
        with patch('urllib.request.urlopen', return_value=io.BytesIO(b': heartbeat\n\n')):
            with self.assertRaisesRegex(RuntimeError, '中断'):
                list(stream_answer('http://localhost:8000', {'question': 'test'}))

    def test_api_stream_returns_steps_then_final_result(self):
        class Retriever:
            def search(self, query, limit):
                return SearchResponse(query=query, expanded_query=query, hits=[])

        class Client:
            model_name = 'fixture'

        service = GroundedAnswerService(Retriever(), Client())
        with patch('sc_rag.api.get_answer_service', return_value=service), TestClient(app) as client:
            response = client.post('/answer/stream', json={'question': 'test'})
        self.assertEqual(response.status_code, 200)
        self.assertIn('text/event-stream', response.headers['content-type'])
        events = list(read_sse(io.BytesIO(response.content)))
        self.assertEqual(events[0][1]['action'], 'classify')
        self.assertEqual(events[-1][0], 'result')
        self.assertEqual(events[-1][1]['status'], 'abstained')
        self.assertEqual([data for kind, data in events if kind == 'step'], events[-1][1]['agent_trace']['steps'])
