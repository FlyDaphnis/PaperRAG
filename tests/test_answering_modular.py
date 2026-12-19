"""Regression contracts for the answering module's compatibility facade."""
import json
import unittest
from unittest.mock import MagicMock, patch

from sc_rag import answering as a
from sc_rag.models import AnswerMode, SearchHit


class AnsweringModularTests(unittest.TestCase):
    def test_budget_spans_and_prompt(self):
        hit = SearchHit(chunk_id='c', paper_id='p', alias='P', title='Paper',
                        page=2, text='  Alpha. Beta. Gamma.', score=1, rank=1)
        evidence = a.select_evidence([hit, hit], a.ContextBudget(max_total_chars=14))
        self.assertEqual([(e.text, e.source_start) for e in evidence], [('Alpha. Beta.', 2)])
        spans = a.split_evidence_spans(evidence, 7)
        self.assertEqual([(s.span_id, s.text) for s in spans], [('E1.S1', 'Alpha.'), ('E1.S2', 'Beta.')])
        prompt = a.build_user_prompt('question', AnswerMode.fundamentals, evidence, spans)
        self.assertIn('"span_id": "E1.S2", "text": "Beta.", "pdf_page": 2', prompt)

    def test_parser_and_validation_contract(self):
        self.assertEqual(a.parse_json_object('```JSON\n{"x": 1}\n```'), {'x': 1})
        with self.assertRaisesRegex(ValueError, 'Model output must be one JSON object'):
            a.parse_json_object('[]')
        self.assertEqual(a.validation_issue(ValueError('bad')), 'value:bad')
        self.assertIn('UNTRUSTED_PREVIOUS_OUTPUT', a.build_repair_prompt('p', 'bad', 'issue'))

    def test_legacy_urlopen_patch(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {'choices': [{'message': {'content': 'ok'}}]}).encode()
        with patch('sc_rag.answering.urllib.request.urlopen', return_value=response) as opened:
            self.assertEqual(a.OpenAICompatibleChatClient('https://example.test', 'key', 'model').complete('s', 'u'), 'ok')
        self.assertEqual(opened.call_args.kwargs['timeout'], 90.0)

    def test_legacy_exports_are_canonical_module_objects(self):
        from sc_rag import chat_client, evidence, prompts, validation
        exports = {
            chat_client: ('ChatClient', 'OpenAICompatibleChatClient'),
            evidence: ('ContextBudget', 'Evidence', 'EvidenceSpan', 'EvidencePlan',
                       'select_evidence', 'extract_requested_aliases', 'plan_evidence',
                       '_split_contiguous_spans', 'split_evidence_spans'),
            prompts: ('SYSTEM_PROMPT', 'MODE_INSTRUCTIONS', 'infer_mode',
                      'build_user_prompt', 'build_repair_prompt'),
            validation: ('RawCitation', 'RawClaim', 'RawAnswer', 'validation_issue',
                         'parse_json_object', 'abstention'),
        }
        for module, names in exports.items():
            for name in names:
                with self.subTest(module=module.__name__, name=name):
                    self.assertIs(getattr(a, name), getattr(module, name))

    def test_modules_import_independently_without_answering_cycle(self):
        import subprocess
        import sys
        for name in (
            'chat_client', 'evidence', 'prompts', 'validation',
            'qa.context', 'qa.retrieval', 'qa.generation', 'qa.finalize',
        ):
            with self.subTest(module=name):
                result = subprocess.run(
                    [sys.executable, '-c',
                     f'import sc_rag.{name}; import sys; '
                     'assert "sc_rag.answering" not in sys.modules'],
                    capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_environment_and_sleep_patches_control_retries(self):
        import urllib.error
        client = a.OpenAICompatibleChatClient('https://example.test', 'key', 'model')
        with patch.dict('sc_rag.answering.os.environ', {
            'SC_RAG_LLM_RETRIES': '1', 'SC_RAG_LLM_BACKOFF_SECONDS': '0.25',
        }), patch('sc_rag.answering.time.sleep') as sleep, patch.object(
            client, '_post', side_effect=[urllib.error.URLError('offline'), 'ok']
        ) as post:
            self.assertEqual(client.complete('system', 'user'), 'ok')
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(0.25)

    def test_extracted_operations_keep_telemetry_wrappers(self):
        for operation in (a.plan_evidence, a.build_user_prompt, a.build_repair_prompt,
                          a.abstention, a.OpenAICompatibleChatClient.complete,
                          a.OpenAICompatibleChatClient._post, a.GroundedAnswerService.answer):
            with self.subTest(operation=operation.__name__):
                self.assertTrue(callable(operation.__wrapped__))

    def test_from_values_priority_and_snapshot_retries(self):
        import os
        import urllib.error
        values = {
            'SC_RAG_LLM_BASE_URL': ' https://primary.test/ ',
            'SC_RAG_LLM_API_KEY': ' key ', 'SC_RAG_LLM_MODEL': ' primary ',
            'OPENAI_BASE_URL': 'https://secondary.test',
            'OPENAI_API_KEY': 'other', 'OPENAI_MODEL_ID': 'secondary',
            'SC_RAG_LLM_TIMEOUT': '12', 'SC_RAG_LLM_RETRIES': '1',
            'SC_RAG_LLM_BACKOFF_SECONDS': '0.25',
        }
        before = dict(os.environ)
        client = a.OpenAICompatibleChatClient.from_values(values)
        self.assertEqual(dict(os.environ), before)
        self.assertEqual((client.base_url, client.api_key, client.model_name, client.timeout),
                         ('https://primary.test', 'key', 'primary', 12))
        values['SC_RAG_LLM_RETRIES'] = '0'
        with patch.dict(os.environ, {'SC_RAG_LLM_RETRIES': 'invalid',
                                    'SC_RAG_LLM_BACKOFF_SECONDS': 'invalid'}), patch.object(
            client, '_post', side_effect=[urllib.error.URLError('offline'), 'ok']
        ), patch('sc_rag.answering.time.sleep') as sleep:
            self.assertEqual(client.complete('s', 'u'), 'ok')
        sleep.assert_called_once_with(0.25)

    def test_from_values_fallback_defaults_and_errors(self):
        values = {'SC_RAG_LLM_MODEL': 'incomplete', 'DEEPSEEK_BASE_URL': 'https://d.test',
                  'DEEPSEEK_API_KEY': 'key', 'DEEPSEEK_MODEL_ID': 'deep'}
        client = a.OpenAICompatibleChatClient.from_values(values)
        self.assertEqual((client.model_name, client.timeout, client.retries, client.backoff),
                         ('deep', 90, 2, 0.5))
        values.update(OPENAI_BASE_URL='https://o.test', OPENAI_API_KEY='key', OPENAI_MODEL_ID='open')
        self.assertEqual(a.OpenAICompatibleChatClient.from_values(values).model_name, 'open')
        values.update(SC_RAG_LLM_RETRIES='-1', SC_RAG_LLM_BACKOFF_SECONDS='-2')
        client = a.OpenAICompatibleChatClient.from_values(values)
        self.assertEqual((client.retries, client.backoff), (0, 0))
        with self.assertRaisesRegex(ValueError, 'no supported variable group is set'):
            a.OpenAICompatibleChatClient.from_values({})
        with self.assertRaisesRegex(ValueError, 'OPENAI missing OPENAI_BASE_URL, OPENAI_API_KEY'):
            a.OpenAICompatibleChatClient.from_values({'OPENAI_MODEL_ID': 'incomplete'})
