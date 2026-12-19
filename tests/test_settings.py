import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sc_rag.settings import Settings


class SettingsTests(unittest.TestCase):
    def test_explicit_environment_wins_over_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '.env'
            path.write_text('SC_RAG_UPLOAD_LIMIT_MIB=12\nSC_RAG_REDIS_URL=redis://localhost:6380/0\n')
            with patch.dict(os.environ, {'SC_RAG_UPLOAD_LIMIT_MIB': '20'}):
                settings = Settings.load(path)
            self.assertEqual(settings.upload_limit_mib, 20)
            self.assertEqual(settings.redis_url, 'redis://localhost:6380/0')
            self.assertEqual(settings.values['SC_RAG_ENV_FILE'], str(path.resolve()))

    def test_invalid_limits_fail_without_echoing_values(self):
        with patch.dict(os.environ, {'SC_RAG_UPLOAD_LIMIT_MIB': '-1'}):
            with self.assertRaises(ValueError):
                Settings.load()

    def test_load_does_not_mutate_process_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '.env'
            path.write_text('SC_RAG_REDIS_URL=redis://secret-host/0\n')
            before = dict(os.environ)
            Settings.load(path)
            self.assertEqual(dict(os.environ), before)

    def test_invalid_model_and_service_configuration_fails_at_load(self):
        for key, value in [('SC_RAG_MANAGED','maybe'), ('SC_RAG_RERANK_K','501'),
                           ('SC_RAG_LLM_TIMEOUT','nan'), ('SC_RAG_LLM_RETRIES','bad'),
                           ('SC_RAG_API_PORT','70000')]:
            with self.subTest(key=key), patch.dict(os.environ, {key:value}):
                with self.assertRaises(ValueError):
                    Settings.load()

    def test_snapshot_freezes_defaults_and_does_not_persist_credentials(self):
        first = Settings.from_values({'OPENAI_API_KEY':'private', 'EMBED_BASE_URL':'https://private.test',
                                      'SC_RAG_LLM_MODEL':'chosen'})
        snapshot = first.public_snapshot()
        self.assertNotIn('private', str(snapshot))
        current = Settings.from_values({'OPENAI_API_KEY':'rotated', 'SC_RAG_LLM_MODEL':'new',
                                        'SC_RAG_RERANK_K':'50'})
        restored = current.with_snapshot(snapshot)
        self.assertEqual(restored.values['OPENAI_API_KEY'], 'rotated')
        self.assertEqual(restored.values['SC_RAG_LLM_MODEL'], 'chosen')
        self.assertNotIn('SC_RAG_RERANK_K', restored.values)
