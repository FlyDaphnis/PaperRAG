"""Opt-in full managed path: real Redis/RQ processes and Qdrant, local model fixtures."""
import json
import os
import subprocess
import sys
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import select

from sc_rag.api import app
from sc_rag.persistence import Database, index_versions
from sc_rag.settings import Settings


@pytest.mark.skipif(not (os.getenv('SC_RAG_TEST_REDIS_URL') and os.getenv('SC_RAG_TEST_QDRANT_URL')),
                    reason='Requires isolated Redis and Qdrant test URLs')
def test_pdf_to_background_answer_and_replay(tmp_path):
    calls = []

    class Models(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(self.path)
            if self.path.endswith('/embeddings'):
                result = {'data': [{'index': position, 'embedding':[1.0, 0.0]}
                                   for position, _ in enumerate(body['input'])]}
            else:
                answer = {'answer':'Alpha evidence supports stochastic computing. [E1.S1]',
                          'evidence_sufficiency':'sufficient', 'confidence':0.9,
                          'claims':[{'text':'Alpha evidence supports stochastic computing.',
                                     'citations':[{'span_id':'E1.S1'}]}],
                          'missing_information':[], 'reason':'supported'}
                result = {'choices':[{'message':{'content':json.dumps(answer)}}]}
                if body.get('stream'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    for character in json.dumps(answer):
                        event = {'choices':[{'delta':{'content':character}, 'finish_reason':None}]}
                        self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode())
                    self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
                    self.wfile.flush()
                    return
            content = json.dumps(result).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Models)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}/v1'
    environment = {key:value for key,value in os.environ.items()
                   if not key.startswith(('SC_RAG_', 'OPENAI_', 'DEEPSEEK_', 'EMBED_', 'RERANK_', 'LANGFUSE_'))}
    environment.update(SC_RAG_MANAGED='true', SC_RAG_DATA_DIR=str(tmp_path),
                       SC_RAG_DATABASE_PATH=str(tmp_path / 'state.sqlite'),
                       SC_RAG_REDIS_URL=os.environ['SC_RAG_TEST_REDIS_URL'],
                       SC_RAG_QDRANT_URL=os.environ['SC_RAG_TEST_QDRANT_URL'],
                       SC_RAG_EMBEDDING_PROVIDER='api', EMBED_BASE_URL=base,
                       EMBED_API_KEY='test-only', EMBED_MODEL_NAME='fixture-model',
                       SC_RAG_LLM_BASE_URL=base, SC_RAG_LLM_API_KEY='test-only', SC_RAG_LLM_MODEL='fixture-model',
                       SC_RAG_RERANK_PROVIDER='none', SC_RAG_LANGFUSE_ENABLED='false')
    env_file = tmp_path / 'worker.env'
    environment['SC_RAG_ENV_FILE'] = str(env_file)
    env_file.write_text('\n'.join(f'{key}={value}' for key,value in environment.items()
                                  if key.startswith(('SC_RAG_', 'EMBED_'))))
    settings = Settings.from_values(environment)
    database = Database(settings.database_path)
    database.initialize()

    def worker(queue):
        result = subprocess.run([sys.executable, '-m', 'sc_rag.workers', '--queue', queue, '--once'],
                                cwd=Path(__file__).resolve().parents[1], env=environment,
                                capture_output=True, text=True, timeout=50)
        assert result.returncode == 0, result.stderr[-3000:]

    try:
        with patch.dict(os.environ, environment, clear=True), \
             patch('sc_rag.managed_api.get_settings', return_value=settings), \
             patch('sc_rag.managed_api.get_database', return_value=database), TestClient(app) as client:
            with fitz.open() as pdf:
                pdf.new_page().insert_text((72, 72), 'Alpha evidence supports stochastic computing and parallel bitstreams.')
                data = pdf.tobytes()
            response = client.post('/documents', files={'file':('paper.pdf', data, 'application/pdf')})
            assert response.status_code == 202, response.text
            document = response.json()
            worker('ingest')
            detail = client.get(f"/documents/{document['id']}").json()
            assert detail['status'] == 'ready', detail
            count_after_ingest = calls.count('/v1/embeddings')
            assert count_after_ingest >= 1
            session = client.post('/sessions', json={'title':'Integration'}).json()
            response = client.post(f"/sessions/{session['id']}/runs",
                                   json={'question':'Explain alpha evidence for stochastic computing', 'mode':'fundamentals'},
                                   headers={'Idempotency-Key':'one'})
            assert response.status_code == 202
            run_id = response.json()['id']
            worker('answer')
            run = client.get(f'/runs/{run_id}').json()
            assert run['status'] == 'succeeded', run
            assert run['result']['status'] == 'answered', run
            frames = client.get(f'/runs/{run_id}/events').text
            assert 'event: step' in frames and 'event: result' in frames
            assert 'event: delta' in frames
            first_sequence = database.list_events(run_id)[0]['seq']
            replay = client.get(f'/runs/{run_id}/events', headers={'Last-Event-ID':str(first_sequence)}).text
            assert f'id: {first_sequence}\n' not in replay
            before = len(calls)
            repeated = client.post(f"/sessions/{session['id']}/runs",
                                   json={'question':run['question'], 'mode':'fundamentals'},
                                   headers={'Idempotency-Key':'one'}).json()
            assert repeated['id'] == run_id
            worker('answer')
            assert len(calls) == before
            assert len(client.get(f"/sessions/{session['id']}/messages").json()) == 2
            embedded = calls.count('/v1/embeddings')
            rebuilt = client.post(f"/documents/{document['id']}/rebuild", json={'parser':'pymupdf'})
            assert rebuilt.status_code == 202, rebuilt.text
            worker('ingest')
            assert client.get(f"/documents/{document['id']}").json()['status'] == 'ready'
            assert calls.count('/v1/embeddings') == embedded, 'Unchanged text must reuse vectors'
            removed = client.delete(f"/documents/{document['id']}")
            assert removed.status_code == 202, removed.text
            assert client.get('/search', params={'q':'alpha evidence'}).json()['hits'] == []
            worker('ingest')
            assert client.get(f"/documents/{document['id']}").json()['status'] == 'deleted'
            assert not Path(document['payload']['original_path']).exists()
            history = client.get(f"/sessions/{session['id']}/messages").json()
            assert history[-1]['deleted_source_paper_ids'] == [document['paper_id']]
            assert history[-1]['payload']['claims'][0]['citations'][0]['excerpt']
    finally:
        with database.engine.connect() as connection:
            collections = [payload['collection'] for payload in connection.execute(select(index_versions.c.payload)).scalars()]
        with closing(QdrantClient(url=environment['SC_RAG_QDRANT_URL'])) as qdrant:
            for collection in collections:
                if qdrant.collection_exists(collection):
                    qdrant.delete_collection(collection)
        database.engine.dispose()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
