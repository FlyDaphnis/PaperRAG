import hashlib
import json
from types import SimpleNamespace

import fitz
import pytest
from sc_rag.corpus_tools import CorpusTools
from sc_rag.persistence import Database, metadata, documents, document_versions, index_versions


@pytest.fixture
def corpus(tmp_path):
    settings = SimpleNamespace(data_dir=tmp_path, database_path=tmp_path/'state.sqlite')
    db = Database(settings.database_path)
    metadata.create_all(db.engine)
    pdf = tmp_path/'original.pdf'
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 50), 'OpenPCDet Open-\nPCDet\nReferences\nopenpcdet')
        doc.save(pdf)
    chunks = tmp_path/'chunks.jsonl'
    chunks.write_text('\n'.join(json.dumps(dict(paper_id='p', alias='Alias', title='Title', text='overlap\u2028\u0085'), ensure_ascii=False) for _ in range(3)))
    with db.transaction() as c:
        c.execute(index_versions.insert().values(id='old', created_at='2020', payload={'chunks_path':str(chunks)}))
        c.execute(documents.insert().values(id='doc', paper_id='p', deleted_at='2022'))
        c.execute(document_versions.insert().values(id='v', document_id='doc', status='ready', created_at='2021', content_hash=hashlib.sha256(pdf.read_bytes()).hexdigest(), payload={'index_version_id':'old','original_path':str(pdf)}))
    yield CorpusTools(settings, 'old'), db, pdf
    db.engine.dispose()


def test_raw_occurrences_pagination_and_reference_preservation(corpus):
    tools, _, _ = corpus
    assert not (tools.settings.data_dir/'raw_pages').exists()
    first = tools.search_fulltext('OpenPCDet', limit=1)
    assert first['complete'] and first['occurrence_total'] == 3
    assert first['document_total'] == 1 and first['next_offset'] == 1
    second = tools.search_fulltext('openpcdet', offset=1)
    assert len(second['matches']) == 2 and second['next_offset'] is None
    raw = tools.read_passages('p', 1)['text']
    assert 'References' in raw
    m = second['matches'][0]
    assert raw[m['match_start']:m['match_end']] == 'Open-\nPCDet'
    assert tools.search_fulltext('.*')['occurrence_total'] == 0
    json.dumps(first)


def test_new_versions_cannot_leak_into_old_snapshot(corpus):
    tools, db, _ = corpus
    with db.transaction() as c:
        c.execute(index_versions.insert().values(id='new', created_at='2030'))
        c.execute(document_versions.insert().values(document_id='doc', status='ready', created_at='2019', payload={'index_version_id':'new','original_path':'/nonexistent'}))
    assert tools.search_fulltext('OpenPCDet')['occurrence_total'] == 3


def test_cache_checksum_rebuild_and_missing_original(corpus):
    tools, _, pdf = corpus
    tools.search_fulltext('OpenPCDet')
    cache = next((tools.settings.data_dir/'raw_pages').glob('*.json'))
    cache.write_text('{}')
    tools = CorpusTools(tools.settings, 'old')
    assert tools.search_fulltext('OpenPCDet')['occurrence_total'] == 3
    pdf.unlink()
    assert tools.search_fulltext('OpenPCDet')['complete']
    cache.unlink()
    tools = CorpusTools(tools.settings, 'old')
    result = tools.search_fulltext('OpenPCDet')
    assert result['incomplete'] and not result['complete']
    assert result['errors'][0]['code'] == 'missing_original'


def test_checksum_change_exclusions_and_validation(corpus):
    tools, _, pdf = corpus
    pdf.write_bytes(b'changed')
    assert tools.search_fulltext('x')['errors'][0]['code'] == 'source_checksum_mismatch'
    excluded = CorpusTools(tools.settings, 'old', ['p'])
    assert excluded.search_papers('')['papers'] == []
    assert not excluded.read_passages('p', 1)['complete']
    with pytest.raises(ValueError): tools.search_fulltext('')
    with pytest.raises(ValueError): tools.search_fulltext('x', offset=-1)
    with pytest.raises(ValueError): tools.execute('__init__', {})


def test_blank_page_is_incomplete(corpus):
    tools, db, pdf = corpus
    pdf.unlink()
    with fitz.open() as doc:
        doc.new_page()
        doc.save(pdf)
    with db.transaction() as c:
        c.execute(document_versions.update().values(content_hash=hashlib.sha256(pdf.read_bytes()).hexdigest()))
    assert not tools.search_fulltext('x')['complete']
    assert tools.search_fulltext('x')['coverage']['documents_failed'] == 1


def test_retriever_ranking_preview_and_snapshot_filter(corpus):
    tools, _, _ = corpus
    class Retriever:
        def search(self, query, limit):
            return [dict(paper_id='outside', text='bad'),
                    dict(paper_id='p', text='cited preview', page=1, chunk_id='c', score=1),
                    dict(paper_id='p', text='duplicate')]
    tools.retriever = Retriever()
    result = tools.search_papers('semantically related')
    assert result['retrieval_ranked']
    assert len(result['papers']) == 1
    assert result['papers'][0]['text'] == 'cited preview'


def test_cache_original_before_publication_and_after_deletion(corpus):
    from sqlalchemy import select
    from sc_rag.corpus_tools import cache_original
    tools, db, pdf = corpus
    with db.engine.connect() as c:
        version = dict(c.execute(select(document_versions)).mappings().one())
    result = cache_original(tools.settings, version)
    assert result == {'complete': True, 'incomplete': False, 'errors': [], 'page_total': 1}
    pdf.unlink()
    assert cache_original(tools.settings, version) == result
    assert tools.search_fulltext('OpenPCDet')['occurrence_total'] == 3


def test_real_bm25_response_hits(corpus):
    from sc_rag.search import BM25Index
    from sc_rag.models import Chunk
    tools, _, _ = corpus
    tools.retriever = BM25Index([Chunk(paper_id='p', chunk_id='c', alias='Alias',
                                     title='Title', page=1, text='OpenPCDet detection')])
    result = tools.search_papers('OpenPCDet')
    assert result['complete'] and result['retrieval_ranked']
    assert result['hits'][0]['paper_id'] == 'p'
    assert result['hits'][0]['text'] == 'OpenPCDet detection'
    json.dumps(result)


def test_repeat_pagination_reuses_bounded_scan(corpus, monkeypatch):
    tools, _, _ = corpus
    tools.search_fulltext('OpenPCDet', limit=1)
    def fail(*args):
        raise AssertionError('Repeated pagination must not rescan')
    with monkeypatch.context() as patch:
        patch.setattr(tools, '_catalog', fail)
        patch.setattr(tools, '_pages', fail)
        result = tools.search_fulltext('OpenPCDet', offset=1)
        assert result['complete'] and len(result['matches']) == 2
        result['matches'][0]['text'] = 'mutated'
        assert tools.search_fulltext('OpenPCDet', offset=1)['matches'][0]['text'] != 'mutated'
    for term in ['a', 'b', 'c', 'd', 'e']:
        tools.search_fulltext(term)
    assert len(tools._scans) == 4
    assert tools._scan_bytes <= 8 * 1024 * 1024


def test_deadline_partial_scan_is_not_cached(corpus, monkeypatch):
    tools, _, _ = corpus
    def pages(version):
        tools.deadline = 0
        return ['OpenPCDet'], []
    with monkeypatch.context() as patch:
        patch.setattr(tools, '_pages', pages)
        result = tools.search_fulltext('OpenPCDet')
    assert not result['complete'] and result['coverage']['documents_complete'] == 0
    assert any(e['code'] == 'deadline' for e in result['errors'])
    assert not tools._scans
    tools.deadline = None
    assert tools.search_fulltext('OpenPCDet')['occurrence_total'] == 3


def test_deadline_extraction_never_persists_partial(corpus, monkeypatch):
    from sqlalchemy import select
    tools, db, _ = corpus
    with db.engine.connect() as c:
        version = dict(c.execute(select(document_versions)).mappings().one())
    original = fitz.Page.get_text
    def slow(page, *args, **kwargs):
        result = original(page, *args, **kwargs)
        tools.deadline = 0
        return result
    monkeypatch.setattr(fitz.Page, 'get_text', slow)
    pages, errors = tools._pages(version)
    assert pages and 'deadline' in errors
    assert not list((tools.settings.data_dir/'raw_pages').glob('*.json'))
    assert tools._pages(version) == ([], ['deadline'])


def test_retriever_deadline_checked_after_call(corpus):
    tools, _, _ = corpus
    class SlowRetriever:
        def search(self, query, limit):
            tools.deadline = 0
            return []
    tools.retriever = SlowRetriever()
    result = tools.search_papers('x')
    assert not result['complete'] and result['hits'] == []
    assert result['errors'][0]['code'] == 'deadline'
