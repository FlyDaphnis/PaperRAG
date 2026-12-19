import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sc_rag.api import app
from sc_rag.persistence import Database


class ManagedApiTests(unittest.TestCase):
    def test_sessions_and_idempotent_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / 'state.sqlite')
            database.initialize()
            with patch('sc_rag.managed_api.get_database', return_value=database), patch('sc_rag.managed_api.dispatch'):
                client = TestClient(app)
                session = client.post('/sessions', json={'title':'Test'}).json()
                first = client.post(f"/sessions/{session['id']}/runs", json={'question':'question','mode':'auto'},headers={'Idempotency-Key':'same'})
                second = client.post(f"/sessions/{session['id']}/runs", json={'question':'question','mode':'auto'},headers={'Idempotency-Key':'same'})
                self.assertEqual(first.status_code,202)
                self.assertEqual(first.json()['id'],second.json()['id'])
                self.assertEqual(client.get('/sessions').status_code,200)
                run = first.json()
                database.finish_run(run['id'], {'answer':'done','status':'answered'})
                response = client.get(f"/runs/{run['id']}/events")
                self.assertIn('event: result',response.text)
                self.assertIn('id: ',response.text)
                self.assertEqual(client.get(f"/runs/{run['id']}/events", headers={'Last-Event-ID':'999'}).status_code, 422)
                self.assertEqual(client.get(f"/runs/{run['id']}/events", headers={'Last-Event-ID':'invalid'}).status_code, 422)

