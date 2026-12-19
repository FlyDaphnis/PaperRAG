import json
import socket
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest
from sc_rag import operations as ops
from sc_rag.settings import Settings


def test_identity_mismatch_never_signals(monkeypatch, tmp_path):
    record = dict(pid=12345, cwd='/owned', command='python worker', born='old')
    monkeypatch.setattr(ops, 'identity', lambda pid: dict(record, born='new'))
    kill = Mock()
    monkeypatch.setattr(ops.os, 'kill', kill)
    with pytest.raises(RuntimeError, match='identity changed'):
        ops.stop(tmp_path / 'pids.json', {'worker': record})
    kill.assert_not_called()


@pytest.mark.parametrize('field,value', [('cwd', '/other'), ('command', 'other'), ('pid', 987), ('born', 'new')])
def test_matches_requires_every_identity_field(monkeypatch, field, value):
    record = dict(pid=123, cwd='/owned', command='python worker', born='old')
    monkeypatch.setattr(ops, 'identity', lambda pid: dict(record, **{field: value}))
    assert not ops.matches(record)


def test_occupied_port_refused_before_launch(monkeypatch, tmp_path):
    sock = Mock()
    sock.bind.side_effect = OSError('occupied')
    monkeypatch.setattr(ops.socket, 'socket', lambda: sock)
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path))
    launch = Mock()
    monkeypatch.setattr(ops.subprocess, 'Popen', launch)
    with pytest.raises(RuntimeError, match='occupied'):
        ops.start(Settings.load(), tmp_path / 'pids.json', {})
    launch.assert_not_called()
    sock.close.assert_called_once()


def test_online_backup_includes_wal(monkeypatch, tmp_path):
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path))
    settings = Settings.load()
    with sqlite3.connect(settings.database_path) as source:
        source.execute('PRAGMA journal_mode=WAL')
        source.execute('CREATE TABLE example (value TEXT)')
        source.execute("INSERT INTO example VALUES ('preserved')")
        source.commit()
        target = ops.backup(settings)
        with sqlite3.connect(target) as restored:
            assert restored.execute('SELECT value FROM example').fetchone() == ('preserved',)


def test_atomic_save_replaces_ledger(tmp_path):
    path = tmp_path / 'pids.json'
    ops.save(path, {'first': 1})
    ops.save(path, {'first': 1, 'second': 2})
    assert json.loads(path.read_text()) == {'first': 1, 'second': 2}
    assert not list(tmp_path.glob('.pids-*'))


def test_manifest_mapping_and_traversal(tmp_path):
    pdf = tmp_path / 'paper.pdf'
    pdf.write_bytes(b'fixture')
    manifest = tmp_path / 'papers.jsonl'
    manifest.write_text(json.dumps({'paper_id': 'p1', 'relative_path': 'paper.pdf'}) + '\n')
    assert ops.manifest_originals(manifest, tmp_path) == {'p1': pdf}
    manifest.write_text(json.dumps({'paper_id': 'p1', 'relative_path': '../outside.pdf'}))
    with pytest.raises(ValueError):
        ops.manifest_originals(manifest, tmp_path)


def test_adopt_delegates_without_loading_embedding_or_real_migration(monkeypatch, tmp_path):
    import sc_rag.corpus as corpus
    import sc_rag.persistence as persistence
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path / 'managed'))
    monkeypatch.setenv('SC_RAG_EMBEDDING_PROVIDER', 'local')
    pdf = tmp_path / 'paper.pdf'
    pdf.write_bytes(b'fixture')
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(json.dumps({'paper_id': 'p1', 'relative_path': 'paper.pdf'}))
    factory = Mock()
    factory.return_value.adopt.return_value = {'id': 'fixture-index'}
    monkeypatch.setattr(corpus, 'CorpusService', factory)
    db = Mock()
    monkeypatch.setattr(persistence, 'Database', Mock(return_value=db))
    migrate = Mock()
    monkeypatch.setattr(ops, 'migrate', migrate)
    settings = Settings.load()
    assert ops.adopt(settings, tmp_path / 'chunks.jsonl', 'fixture-collection', manifest_path=manifest, repo_root=tmp_path) == {'index_version_id': 'fixture-index'}
    factory.return_value.adopt.assert_called_once_with(tmp_path / 'chunks.jsonl', 'fixture-collection', None, originals={'p1': pdf})
    assert not hasattr(factory.call_args.kwargs['embedder'], 'encode')
    db.engine.dispose.assert_called_once()
    migrate.assert_called_once_with(settings)


def test_queue_status_actual_registry_and_redaction(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    from redis import Redis
    from rq import Worker
    monkeypatch.setenv('SC_RAG_DATA_DIR', str(tmp_path))
    connection = Mock()
    monkeypatch.setattr(Redis, 'from_url', Mock(return_value=connection))
    worker = Mock(last_heartbeat=datetime.now(timezone.utc), worker_ttl=420)
    worker.get_state.return_value = 'idle'
    worker.queue_names.return_value = ['ingest', 'answer']
    monkeypatch.setattr(Worker, 'all', Mock(return_value=[worker]))
    result = ops.queue_status(Settings.load())
    assert result['redis'] == result['rq_status'] == 'ok'
    assert result['rq']['answer'][0]['fresh']
    connection.ping.side_effect = RuntimeError('redis://SECRET@host')
    result = ops.queue_status(Settings.load())
    assert result['redis'] == 'unavailable'
    assert 'SECRET' not in json.dumps(result)
