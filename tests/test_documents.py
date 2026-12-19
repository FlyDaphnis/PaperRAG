import fitz
import pytest
from sc_rag.documents import DocumentService
from sc_rag.persistence import Database, metadata
from sc_rag.settings import Settings

@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path))
    settings = Settings.load()
    db = Database(settings.database_path)
    metadata.create_all(db.engine)
    return DocumentService(db, settings)

def pdf():
    doc = fitz.open()
    doc.new_page().insert_text((72,72), 'A document containing searchable evidence.')
    return doc.tobytes()

def test_upload_duplicate_and_tombstone(service):
    first = service.upload('paper.pdf', pdf())
    assert first['status'] == 'queued'
    assert len(first['jobs']) == len(first['versions']) == 1
    content = pdf()
    second = service.upload('second.pdf', content)
    assert service.upload('renamed.pdf', content)['id'] == second['id']
    service.delete(first['id'])
    assert service.get_document(first['id'])['deleted_at']
    assert __import__('pathlib').Path(first['payload']['original_path']).exists()

@pytest.mark.parametrize('name,content', [('../x.pdf', b'%PDF-'), ('x.pdf', b'hello'), ('x.txt', b'%PDF-')])
def test_invalid(service, name, content):
    with pytest.raises(ValueError): service.upload(name, content)

def test_execute_and_failed_rebuild_preserves_ready(service, monkeypatch):
    from sc_rag.corpus import CorpusService
    from qdrant_client import QdrantClient
    from sc_rag.persistence import jobs
    from test_corpus import Embeddings
    service.corpus = CorpusService(service.db, service.settings, client=QdrantClient(':memory:'), embedder=Embeddings())
    doc = service.upload('paper.pdf', pdf())
    result = service.execute(doc['job_id'])
    assert result['status'] == 'ready'
    with service.db.transaction() as c:
        c.execute(jobs.update().where(jobs.c.id == doc['job_id']).values(status='succeeded'))
    rebuilt = service.rebuild(doc['id'])
    assert rebuilt['status'] == 'ready'
    def fail(*args, **kwargs): raise ValueError('parser failed')
    monkeypatch.setattr('sc_rag.documents.parse_pdf', fail)
    with pytest.raises(ValueError): service.execute(rebuilt['job_id'])
    assert service.get_document(doc['id'])['status'] == 'ready'

def test_delete_job_removes_managed_copy_and_publishes(service):
    from sc_rag.corpus import CorpusService
    from qdrant_client import QdrantClient
    from test_corpus import Embeddings
    from pathlib import Path
    service.corpus = CorpusService(service.db, service.settings, client=QdrantClient(':memory:'), embedder=Embeddings())
    doc = service.upload('paper.pdf', pdf())
    assert doc['jobs'][0]['payload']['config_snapshot'] == service.settings.public_snapshot()
    service.execute(doc['job_id'])
    deleted = service.delete(doc['id'])
    assert deleted['jobs'][-1]['kind'] == 'cleanup'
    service.execute(deleted['job_id'])
    assert not Path(doc['payload']['original_path']).exists()
    assert (service.settings.data_dir / 'raw_pages' / (doc['versions'][0]['content_hash'] + '.json')).exists()
    with service.db.engine.connect() as c:
        snapshot = service.corpus.snapshot(c)
    assert Path(snapshot['payload']['chunks_path']).read_text() == ''


def test_upload_limit_can_exceed_fifty_mib(service):
    from dataclasses import replace
    service.settings = replace(service.settings, upload_limit_mib=52)
    large = fitz.open(stream=pdf(), filetype='pdf')
    xref = large.get_new_xref()
    large.update_object(xref, '<<>>')
    large.update_stream(xref, b' ' * (51 * 1024 * 1024), compress=False)
    large[0].set_contents(xref)
    content = large.tobytes(deflate=False)
    assert len(content) > 50 * 1024 * 1024
    assert service.upload('large.pdf', content)['status'] == 'queued'


def test_execute_uses_enqueued_snapshot_and_reports_stages(service, monkeypatch):
    from sc_rag.corpus import CorpusService
    from sc_rag.settings import Settings
    from sc_rag.parsers import ParsedDocument
    from qdrant_client import QdrantClient
    from test_corpus import Embeddings
    service.settings = Settings.from_values({**service.settings.values, 'SC_RAG_PARSER_TIMEOUT': '17'})
    doc = service.upload('paper.pdf', pdf())
    service.settings = Settings.from_values({**service.settings.values, 'SC_RAG_PARSER_TIMEOUT': '99'})
    service.corpus = CorpusService(service.db, service.settings, client=QdrantClient(':memory:'), embedder=Embeddings())
    stages = []
    original = service._stage
    def stage(document, version, state):
        original(document, version, state)
        stages.append(service.get_document(document['id'])['versions'][-1]['status'])
    def parse(path, **kwargs):
        assert kwargs['timeout'] == 17
        return ParsedDocument([(1, 'evidence')], 'pymupdf', 'test')
    monkeypatch.setattr(service, '_stage', stage)
    monkeypatch.setattr('sc_rag.documents.parse_pdf', parse)
    service.execute(doc['job_id'])
    assert stages == ['parsing', 'chunking', 'indexing']


def test_lost_worker_cannot_publish_or_mark_failed(service, monkeypatch):
    from sc_rag.tasks import claim_job
    from sc_rag.persistence import jobs
    from sc_rag.corpus import CorpusService
    from qdrant_client import QdrantClient
    from test_corpus import Embeddings
    class Expiring(Embeddings):
        def encode(self, texts):
            with service.db.transaction() as c:
                c.execute(jobs.update().where(jobs.c.id == doc['job_id']).values(claim_token='replacement'))
            return super().encode(texts)
    service.corpus = CorpusService(service.db, service.settings, client=QdrantClient(':memory:'), embedder=Expiring())
    doc = service.upload('paper.pdf', pdf())
    claimed = claim_job(service.db, doc['job_id'])
    with pytest.raises(ValueError, match='lease'): service.execute(doc['job_id'], claim_token=claimed['claim_token'])
    with service.db.engine.connect() as c: assert service.corpus.snapshot(c) is None
    assert service.get_document(doc['id'])['versions'][-1]['status'] == 'indexing'
    service.corpus.cleanup()
    assert not service.corpus.client.get_collections().collections
