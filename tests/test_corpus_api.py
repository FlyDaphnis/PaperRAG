from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from sc_rag.api import app
from sc_rag.persistence import Database, index_versions, settings, documents


def test_fulltext_pinning_export_and_deletion(tmp_path):
    db = Database(tmp_path / 'state.sqlite')
    db.initialize()
    with db.transaction() as c:
        c.execute(index_versions.insert().values(id='v1', status='ready', payload={}))
        c.execute(settings.insert().values(key='active_index_version', value='v1'))
        c.execute(documents.insert().values(id='d', paper_id='deleted', deleted_at='now', payload={}))
    calls = []
    from sc_rag.corpus_tools import CorpusTools
    class Fake:
        _normalized = staticmethod(CorpusTools._normalized)
        def __init__(self, config, version, excluded_paper_ids=()):
            assert version == 'v1'
            assert 'deleted' in excluded_paper_ids
        def search_fulltext(self, term, paper_ids=None, offset=0, limit=50):
            # Scanning must not hold a database write lock.
            with db.transaction() as connection:
                connection.execute(settings.update().where(settings.c.key == 'active_index_version').values(value='v1'))
            import time
            assert time.monotonic() < self.deadline <= time.monotonic() + 60
            calls.append(offset)
            return {'matches': [{'paper_id': 'p', 'page': offset + 1, 'text': 'hit', 'title': 'Title', 'match_start': 0, 'match_end': 3}],
                    'occurrence_total': 2, 'document_total': 1, 'complete': True,
                    'next_offset': 1 if offset == 0 else None}
    with (
        patch("sc_rag.tools.corpus.CorpusTools", Fake),
        patch("sc_rag.managed_api.get_database", return_value=db),
        patch("sc_rag.managed_api.get_settings", return_value=SimpleNamespace(data_dir=tmp_path)),
    ):
        client = TestClient(app)
        assert client.get('/corpus/fulltext', params={'term': 'a', 'offset': 1}).status_code == 422
        assert client.get('/corpus/fulltext', params={'term': 'a'}).json()['index_version_id'] == 'v1'
        token = client.get('/corpus/fulltext', params={'term': 'a'}).json()['search_token']
        params = {'term': 'a', 'index_version_id': 'v1', 'search_token': token}
        assert client.get('/corpus/fulltext', params={**params, 'offset': 1}).status_code == 200
        assert client.get('/corpus/fulltext', params={**params, 'term': 'different', 'offset': 1}).status_code == 409
        assert client.get('/corpus/fulltext', params={**params, 'paper_ids': 'p', 'offset': 1}).status_code == 409
        response = client.get('/corpus/fulltext/export', params=params)
        assert response.json()['complete'] is True
        assert '### PDF page 2' in response.json()['markdown']
        assert '> hit' in response.json()['markdown']
        assert '```json' not in response.json()['markdown']
        assert calls[-2:] == [0, 1]
        with db.transaction() as c:
            c.execute(documents.insert().values(id='new-deletion', paper_id='p', deleted_at='now', payload={}))
        assert client.get('/corpus/fulltext', params={**params, 'offset': 1}).status_code == 409
        assert client.get('/corpus/fulltext/export', params=params).status_code == 409
        fresh = client.get('/corpus/fulltext', params={'term': 'a'}).json()
        assert fresh['search_token'] != token
        with db.transaction() as c:
            c.execute(index_versions.update().values(status='retired'))
        assert client.get('/corpus/fulltext', params={'term': 'a', 'index_version_id': 'v1'}).status_code == 410


def test_keyword_ui_apptest():
    from streamlit.testing.v1 import AppTest
    def render():
        import streamlit as st
        from ui.managed import render_fulltext
        class Client:
            def request(self, method, path):
                return {'index_version_id': 'v1', 'search_token': 'token', 'occurrence_total': 1, 'document_total': 1, 'complete': True,
                        'matches': [{'paper_id': 'p', 'page': 3, 'text': 'keyword evidence'}],
                        'next_offset': None}
        render_fulltext(st, Client())
    test = AppTest.from_function(render).run()
    test.text_input[0].input('keyword').run()
    test.button[0].click().run()
    assert not test.exception
    assert any('PDF 页码 3' in item.value for item in test.caption)
    assert test.text[0].value == 'keyword evidence'


def test_real_corpus_export(tmp_path):
    import json
    import hashlib
    import fitz
    from sc_rag.persistence import document_versions
    config = SimpleNamespace(data_dir=tmp_path, database_path=tmp_path / 'state.sqlite')
    db = Database(config.database_path)
    db.initialize()
    original = tmp_path / 'original.pdf'
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 50), 'keyword evidence')
        pdf.save(original)
    directory = tmp_path / 'indexes' / 'v1'
    directory.mkdir(parents=True)
    chunks = directory / 'chunks.jsonl'
    chunks.write_text(json.dumps({'paper_id': 'p', 'alias': 'A', 'title': 'Paper title'}))
    with db.transaction() as c:
        c.execute(index_versions.insert().values(id='v1', status='ready', payload={'chunks_path': str(chunks)}))
        c.execute(documents.insert().values(id='d', paper_id='p', payload={}))
        c.execute(document_versions.insert().values(document_id='d', status='ready', content_hash=hashlib.sha256(original.read_bytes()).hexdigest(), payload={'index_version_id': 'v1', 'original_path': str(original)}))
    with patch('sc_rag.managed_api.get_database', return_value=db), patch('sc_rag.managed_api.get_settings', return_value=config):
        client = TestClient(app)
        params = {'term': 'keyword', 'index_version_id': 'v1'}
        token = client.get('/corpus/fulltext', params=params).json()['search_token']
        response = client.get('/corpus/fulltext/export', params={**params, 'search_token': token})
    assert response.status_code == 200
    result = response.json()
    assert result['complete'] and result['all_pages_fetched']
    assert '## Paper title' in result['markdown']
    assert '### PDF page 1' in result['markdown']
    assert 'Occurrences: 1; matching documents: 1' in result['markdown']
    assert '> keyword evidence' in result['markdown']
    assert str(tmp_path) not in response.text


def test_ui_stale_search_restarts():
    from streamlit.testing.v1 import AppTest
    def render():
        import streamlit as st
        from ui.managed import render_fulltext
        class Client:
            def request(self, method, path):
                if 'offset=' in path or '/export?' in path:
                    assert 'search_token=token' in path
                    raise RuntimeError('请求失败（409）：restart search')
                return {'index_version_id': 'v1', 'search_token': 'token', 'next_offset': 1}
        render_fulltext(st, Client())
    test = AppTest.from_function(render).run()
    test.text_input[0].input('keyword').run()
    test.button[0].click().run()
    test.button[1].click().run()
    assert not test.exception
    assert any('重新开始' in item.value for item in test.warning)
