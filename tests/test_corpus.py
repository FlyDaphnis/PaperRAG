from pathlib import Path
from qdrant_client import QdrantClient
from sqlalchemy import select
from sc_rag.corpus import CorpusService
from sc_rag.persistence import Database, metadata, settings, index_versions
from sc_rag.settings import Settings
from sc_rag.parent_child import build_document_chunks
from sc_rag.qdrant_store import point_id

class Embeddings:
    model_name = 'fake-model'
    def __init__(self): self.calls = []
    def encode(self, texts):
        self.calls.extend(texts)
        return [[1., 2., 3.] for _ in texts]

def test_publish_reuse_adopt_and_gc(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path))
    config = Settings.load()
    db = Database(config.database_path)
    metadata.create_all(db.engine)
    embedder = Embeddings()
    client = QdrantClient(':memory:')
    service = CorpusService(db, config, client=client, embedder=embedder)
    parents, chunks = build_document_chunks([(1, 'Some searchable evidence.')], 'p1', 'alias', 'Title')
    one = service.publish(chunks, parents)
    calls = len(embedder.calls)
    two = service.publish(chunks, parents)
    assert len(embedder.calls) == calls
    point = client.retrieve(two['payload']['collection'], [point_id(chunks[0].chunk_id)])[0]
    assert point.payload['source_checksum'] == two['payload']['manifest']['chunks_sha256']
    adopted = service.adopt(two['payload']['chunks_path'], two['payload']['collection'], two['payload']['parents_path'])
    assert len(embedder.calls) == calls
    service.cleanup()
    assert not Path(one['payload']['chunks_path']).exists()
    assert Path(two['payload']['chunks_path']).exists()
    with db.engine.connect() as c:
        assert c.execute(select(settings.c.value).where(settings.c.key == 'active_index_version')).scalar() == adopted['id']

def test_failed_count_keeps_pointer(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path))
    config = Settings.load(); db = Database(config.database_path); metadata.create_all(db.engine)
    service = CorpusService(db, config, client=QdrantClient(':memory:'), embedder=Embeddings())
    parents, chunks = build_document_chunks([(1, 'Evidence')], 'p', 'alias', 'Title')
    first = service.publish(chunks, parents)
    import pytest
    with pytest.raises(ValueError): service.publish(chunks * 2, parents)
    with db.engine.connect() as c: assert service.snapshot(c)['id'] == first['id']


def test_real_qdrant_publication_and_reuse(tmp_path, monkeypatch):
    """Opt-in isolated server test; never uses the production/default URL."""
    import os
    import pytest
    url = os.environ.get('SC_RAG_TEST_QDRANT_URL')
    if not url:
        pytest.skip('SC_RAG_TEST_QDRANT_URL is not configured')
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('SC_RAG_DATABASE_PATH', str(tmp_path / 'test.sqlite3'))
    config = Settings.load()
    db = Database(config.database_path)
    metadata.create_all(db.engine)
    embedder = Embeddings()
    client = QdrantClient(url=url)
    service = CorpusService(db, config, client=client, embedder=embedder)
    created = []
    original_create = client.create_collection

    def track_create(name, **kwargs):
        created.append(name)
        return original_create(name, **kwargs)

    monkeypatch.setattr(client, 'create_collection', track_create)
    parents, chunks = build_document_chunks([(1, 'Some searchable evidence.')], 'p1', 'alias', 'Title')
    try:
        first = service.publish(chunks, parents)
        original_bytes = Path(first['payload']['chunks_path']).read_bytes()
        calls = len(embedder.calls)
        # Change metadata, while keeping the exact embedding passage unchanged.
        changed = [chunk.model_copy(update={'alias': 'renamed'}) for chunk in chunks]
        changed_parents = [parent.model_copy(update={'alias': 'renamed'}) for parent in parents]
        second = service.publish(changed, changed_parents)
        assert len(embedder.calls) == calls
        assert first['payload']['manifest']['chunks_sha256'] != second['payload']['manifest']['chunks_sha256']
        assert Path(first['payload']['chunks_path']).read_bytes() == original_bytes
        for snapshot in (first, second):
            payload = snapshot['payload']
            assert client.count(payload['collection'], exact=True).count == len(chunks)
            assert client.get_collection(payload['collection']).config.metadata['sc_rag'] == payload['manifest']
            points = client.retrieve(payload['collection'], [point_id(x.chunk_id) for x in chunks], with_vectors=True)
            assert all(p.payload['source_checksum'] == payload['manifest']['chunks_sha256'] for p in points)
        adopted = service.adopt(second['payload']['chunks_path'], second['payload']['collection'])
        assert len(embedder.calls) == calls
        with db.engine.connect() as c:
            assert service.snapshot(c)['id'] == adopted['id']
        service.cleanup()
        assert not client.collection_exists(first['payload']['collection'])
        assert client.collection_exists(second['payload']['collection'])
    finally:
        for collection in created:
            if client.collection_exists(collection):
                client.delete_collection(collection)
        client.close()
        db.engine.dispose()


def test_build_releases_sqlite_and_adoption_is_idempotent(tmp_path):
    from sc_rag.persistence import documents, document_versions
    config = Settings.from_values({'SC_RAG_DATA_DIR': str(tmp_path)})
    db = Database(config.database_path); metadata.create_all(db.engine)
    class Probe(Embeddings):
        def encode(self, texts):
            # A separate writer can commit while embeddings are in progress.
            with db.transaction() as c:
                c.execute(settings.insert().values(key='probe', value=True))
            return super().encode(texts)
    corpus = CorpusService(db, config, client=QdrantClient(':memory:'), embedder=Probe())
    parents, chunks = build_document_chunks([(1, 'Evidence')], 'p', 'alias', 'Title')
    initial = corpus.publish(chunks, parents)
    source = tmp_path / 'source.pdf'
    source.write_bytes(b'original source')
    first = corpus.adopt(initial['payload']['chunks_path'], initial['payload']['collection'], originals={'p': source})
    second = corpus.adopt(initial['payload']['chunks_path'], initial['payload']['collection'], originals={'p': source})
    assert first['id'] == second['id']
    with db.engine.connect() as c:
        docs = c.execute(select(documents)).mappings().all()
        assert len(docs) == 1
        assert Path(docs[0]['payload']['original_path']).read_bytes() == source.read_bytes()
        assert len(c.execute(select(document_versions)).all()) == 1
    assert first['payload']['config_snapshot'] == config.public_snapshot()


def test_gc_retires_completed_but_retains_pending_runs(tmp_path):
    from sc_rag.persistence import runs
    config = Settings.from_values({'SC_RAG_DATA_DIR': str(tmp_path)})
    db = Database(config.database_path); db.initialize()
    corpus = CorpusService(db, config, client=QdrantClient(':memory:'), embedder=Embeddings())
    parents, chunks = build_document_chunks([(1, 'Evidence')], 'p', 'alias', 'Title')
    first = corpus.publish(chunks, parents)
    session = db.create_session()
    pending = db.create_run(session['id'], 'question', 'answer')
    corpus.publish(chunks, parents); corpus.publish(chunks, parents)
    corpus.cleanup()
    assert Path(first['payload']['chunks_path']).exists()
    with db.transaction() as c:
        c.execute(runs.update().where(runs.c.id == pending['id']).values(status='succeeded', result={'evidence': 'preserved excerpt'}))
    corpus.cleanup()
    assert not Path(first['payload']['chunks_path']).exists()
    with db.engine.connect() as c:
        assert c.execute(select(index_versions.c.status).where(index_versions.c.id == first['id'])).scalar() == 'retired'
    assert db.get_run(pending['id'])['result']['evidence'] == 'preserved excerpt'


def test_failed_build_and_gc_are_retryable(tmp_path, monkeypatch):
    import pytest
    config = Settings.from_values({'SC_RAG_DATA_DIR': str(tmp_path)})
    db = Database(config.database_path); metadata.create_all(db.engine)
    client = QdrantClient(':memory:')
    corpus = CorpusService(db, config, client=client, embedder=Embeddings())
    parents, chunks = build_document_chunks([(1, 'Evidence')], 'p', 'alias', 'Title')
    upsert = client.upsert
    def fail(*args, **kwargs): raise ConnectionError('offline')
    monkeypatch.setattr(client, 'upsert', fail)
    with pytest.raises(ConnectionError): corpus.publish(chunks, parents)
    assert not list((tmp_path / 'indexes').glob('*/staging.json'))
    assert not client.get_collections().collections
    monkeypatch.setattr(client, 'upsert', upsert)
    first = corpus.publish(chunks, parents)
    corpus.publish(chunks, parents); corpus.publish(chunks, parents)
    delete = client.delete_collection
    monkeypatch.setattr(client, 'delete_collection', fail)
    with pytest.raises(ConnectionError): corpus.cleanup()
    with db.engine.connect() as c:
        assert c.execute(select(index_versions.c.status).where(index_versions.c.id == first['id'])).scalar() == 'cleanup_pending'
    monkeypatch.setattr(client, 'delete_collection', delete)
    corpus.cleanup()
    assert not client.collection_exists(first['payload']['collection'])


def test_endpoint_fingerprint_prevents_vector_reuse(tmp_path):
    import hashlib
    config = Settings.from_values({'SC_RAG_DATA_DIR': str(tmp_path), 'SC_RAG_EMBEDDING_PROVIDER': 'api', 'EMBED_BASE_URL': 'https://first.example/v1/'})
    db = Database(config.database_path); metadata.create_all(db.engine)
    embeddings = Embeddings()
    corpus = CorpusService(db, config, client=QdrantClient(':memory:'), embedder=embeddings)
    parents, chunks = build_document_chunks([(1, 'Evidence')], 'p', 'alias', 'Title')
    first = corpus.publish(chunks, parents)
    assert first['payload']['embedding_config']['embedding_endpoint_sha256'] == hashlib.sha256(b'https://first.example/v1').hexdigest()
    assert 'first.example' not in str(first['payload'])
    calls = len(embeddings.calls)
    corpus.settings = Settings.from_values({**config.values, 'EMBED_BASE_URL': 'https://second.example/v1'})
    corpus.publish(chunks, parents)
    assert len(embeddings.calls) > calls


def test_empty_publication_never_loads_model(tmp_path, monkeypatch):
    config = Settings.from_values({'SC_RAG_DATA_DIR': str(tmp_path)})
    db = Database(config.database_path); metadata.create_all(db.engine)
    corpus = CorpusService(db, config)
    def fail(*args, **kwargs): raise AssertionError('model initialized')
    monkeypatch.setattr('sc_rag.corpus.SentenceTransformerEmbedder', fail)
    corpus.publish([], [])
