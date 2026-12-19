import pytest
from sqlalchemy import select
from sc_rag.persistence import Database, jobs
from sc_rag import tasks

@pytest.fixture
def db(tmp_path):
    db = Database(tmp_path / 'db.sqlite')
    db.initialize()
    yield db
    db.engine.dispose()

def job(db, queue='answer'):
    with db.transaction() as c:
        c.execute(jobs.insert().values(id='job', queue=queue, kind=queue))

def test_claim_fences_duplicate_delivery(db):
    job(db)
    claimed = tasks.claim_job(db, 'job')
    assert claimed['attempts'] == 1
    assert tasks.claim_job(db, 'job') is None
    assert not tasks.heartbeat(db, 'job', 'wrong-token')
    assert tasks.heartbeat(db, 'job', claimed['claim_token'])

def test_stale_completion_cannot_write(db):
    job(db)
    claimed = tasks.claim_job(db, 'job')
    assert not tasks.complete_job(db, claimed, token='wrong')
    assert tasks.complete_job(db, claimed)
    assert tasks.claim_job(db, 'job') is None

def test_answer_completion_is_atomic(db):
    run = db.create_run(db.create_session()['id'], 'question', 'auto')
    with db.engine.connect() as c:
        ident = c.execute(select(jobs.c.id)).scalar_one()
    claimed = tasks.claim_job(db, ident)
    assert tasks.complete_job(db, claimed, result={'answer': 'ok'})
    assert db.get_run(run['id'])['status'] == 'succeeded'
    assert len(db.list_messages(run['session_id'])) == 2
    assert not tasks.complete_job(db, claimed, result={'answer': 'duplicate'})

def test_expired_answer_is_interrupted_never_requeued(db, monkeypatch):
    from types import SimpleNamespace
    run = db.create_run(db.create_session()['id'], 'question', 'auto')
    with db.engine.connect() as c:
        ident = c.execute(select(jobs.c.id)).scalar_one()
    claimed = tasks.claim_job(db, ident)
    with db.transaction() as c:
        c.execute(jobs.update().values(heartbeat_at='2000-01-01'))
    monkeypatch.setattr(tasks, '_rq_state', lambda *a: 'started')
    assert tasks.reconcile(db, SimpleNamespace(), connection=object()) == 1
    assert db.get_run(run['id'])['status'] == 'interrupted'
    assert tasks.claim_job(db, ident) is None
    assert not tasks.complete_job(db, claimed, result={'answer': 'late'})

def test_ingest_crashes_retry_only_three_times(db, monkeypatch):
    from types import SimpleNamespace
    job(db, 'ingest')
    monkeypatch.setattr(tasks, '_rq_state', lambda *a: None)
    for attempt in range(3):
        claimed = tasks.claim_job(db, 'job')
        assert claimed['attempts'] == attempt + 1
        with db.transaction() as c:
            c.execute(jobs.update().values(heartbeat_at='2000-01-01'))
        tasks.reconcile(db, SimpleNamespace(), connection=object())
    assert tasks.claim_job(db, 'job') is None
    with db.engine.connect() as c:
        assert c.execute(select(jobs.c.status)).scalar_one() == 'failed'

def test_dispatch_replays_missing_redis_job_with_same_id(db, monkeypatch):
    from types import SimpleNamespace
    job(db)
    sent = []
    states = {}
    monkeypatch.setattr(tasks.Redis, 'from_url', lambda *a, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(tasks, '_rq_state', lambda conn, ident: states.get(ident))
    class Queue:
        def __init__(self, name, **kw):
            assert name == 'answer'
        def enqueue_call(self, **kw):
            sent.append(kw)
            states[kw['job_id']] = 'queued'
    monkeypatch.setattr(tasks, 'Queue', Queue)
    settings = SimpleNamespace(redis_url='redis://localhost', answer_timeout=30, ingest_timeout=60, values={'SECRET': 'never serialize'})
    assert tasks.dispatch_pending(db, settings) == 1
    assert tasks.dispatch_pending(db, settings) == 0
    states.clear()
    assert tasks.dispatch_pending(db, settings) == 1
    assert [item['job_id'] for item in sent] == ['job', 'job']
    assert 'SECRET' not in repr(sent)

@pytest.mark.parametrize('queue', ['answer', 'ingest'])
def test_execution_context_covers_business_and_completion(db, monkeypatch, queue):
    from types import SimpleNamespace
    from sc_rag import observability, runtime
    from sc_rag.settings import Settings
    settings = Settings.load()
    monkeypatch.setattr(Settings, 'load', lambda *a: settings)
    monkeypatch.setattr(Settings, 'install_environment_defaults', lambda *a: None)
    monkeypatch.setattr(observability, 'enabled', lambda: False)
    seen = []
    if queue == 'answer':
        run = db.create_run(db.create_session()['id'], 'question', 'auto')
        with db.engine.connect() as c:
            ident = c.execute(select(jobs.c.id)).scalar_one()
        expected = dict(session_id=run['session_id'], run_id=run['id'], job_id=ident, index_version=None, prompt_version=1)
        def answer(*a, **kw):
            seen.append(dict(observability._execution.get()))
            return SimpleNamespace(model_dump=lambda **kw: {'answer': 'ok'})
        monkeypatch.setattr(runtime, 'build_answer_service', lambda *a, **kw: SimpleNamespace(answer=answer))
    else:
        job(db, queue)
        ident = 'job'
        expected = dict(job_id=ident, index_version='idx', parser='pymupdf')
        with db.transaction() as c:
            c.execute(jobs.update().values(payload={'index_version_id': 'idx', 'parser': 'pymupdf'}))
        class Documents:
            def __init__(self, *a): pass
            def execute(self, ident, **kwargs): seen.append(dict(observability._execution.get()))
        monkeypatch.setattr("sc_rag.services.documents.DocumentService", Documents)
    original = tasks.complete_job
    def complete(*a, **kw):
        seen.append(dict(observability._execution.get()))
        return original(*a, **kw)
    monkeypatch.setattr(tasks, 'complete_job', complete)
    monkeypatch.setattr(tasks, 'notify_run', lambda *a: None)
    tasks.run_job(ident, str(db.path))
    assert seen == [expected, expected]
    assert not observability._execution.get()

def test_notification_failure_is_only_a_hint(monkeypatch):
    from types import SimpleNamespace
    def unavailable(*a, **kw): raise ConnectionError('offline')
    monkeypatch.setattr(tasks.Redis, 'from_url', unavailable)
    tasks.notify_run(SimpleNamespace(redis_url='redis://localhost'), 'run')

@pytest.fixture
def real_redis():
    """Explicit opt-in, with per-test RQ queues and keys; never flush Redis."""
    import os
    from redis import Redis
    url = os.environ.get('SC_RAG_TEST_REDIS_URL')
    if not url:
        pytest.skip('Set SC_RAG_TEST_REDIS_URL to an isolated Redis instance')
    connection = Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
    connection.ping()
    yield connection
    connection.close()


def test_real_rq_delivery_and_redis_loss_replay(db, real_redis, monkeypatch):
    import os
    from uuid import uuid4
    from types import SimpleNamespace
    from rq import Queue, SimpleWorker
    from rq.job import Job
    from sc_rag.settings import Settings

    # Queue isolation permits concurrent runs without touching other jobs.
    queue_name = f'scrag-test-{uuid4().hex}'
    queue = Queue(queue_name, connection=real_redis)
    session = db.create_session()
    run = db.create_run(session['id'], 'question', 'auto')
    with db.engine.connect() as c:
        ident = c.execute(select(jobs.c.id)).scalar_one()
    settings = SimpleNamespace(redis_url=os.environ['SC_RAG_TEST_REDIS_URL'],
                               answer_timeout=30, ingest_timeout=30, values={})
    monkeypatch.setattr(tasks, 'Queue', lambda *a, **kw: queue)
    worker_settings = Settings.load()
    monkeypatch.setattr(Settings, 'load', lambda *a: worker_settings)
    monkeypatch.setattr(Settings, 'install_environment_defaults', lambda *a: None)
    from sc_rag import runtime, observability
    monkeypatch.setattr(observability, 'enabled', lambda: False)
    monkeypatch.setattr(runtime, 'build_answer_service', lambda *a, **kw: SimpleNamespace(
        answer=lambda *a, **kw: SimpleNamespace(model_dump=lambda **kw: {'answer': 'offline integration result'})))
    monkeypatch.setattr(tasks, 'notify_run', lambda *a: None)
    try:
        assert tasks.dispatch_pending(db, settings) == 1
        assert tasks.dispatch_pending(db, settings) == 0
        assert queue.job_ids == [ident]
        # Simulate losing the queued Redis delivery while the SQLite outbox survives.
        queue.remove(ident)
        Job.fetch(ident, connection=real_redis).delete()
        assert tasks.dispatch_pending(db, settings) == 1
        assert queue.job_ids == [ident]
        SimpleWorker([queue], connection=real_redis).work(burst=True)
        assert db.get_run(run['id'])['status'] == 'succeeded'
        assert db.get_run(run['id'])['result']['answer'] == 'offline integration result'
        assert len(db.list_messages(session['id'])) == 2
        assert tasks.dispatch_pending(db, settings) == 0
    finally:
        queue.empty()
        for registry in (queue.started_job_registry, queue.finished_job_registry, queue.failed_job_registry):
            real_redis.delete(registry.key)
        real_redis.delete(Job.key_for(ident))
        queue.delete(delete_jobs=True)


def test_real_redis_notification_channel(real_redis):
    import os
    from uuid import uuid4
    from types import SimpleNamespace
    run_id = uuid4().hex
    channel = f'sc_rag:run:{run_id}'
    settings = SimpleNamespace(redis_url=os.environ['SC_RAG_TEST_REDIS_URL'])
    with real_redis.pubsub() as subscriber:
        subscriber.subscribe(channel)
        assert subscriber.get_message(timeout=2)['type'] == 'subscribe'
        tasks.notify_run(settings, run_id, 7)
        message = subscriber.get_message(timeout=2)
        assert message['channel'] == channel.encode()
        assert message['data'] == b'7'


def test_worker_uses_snapshot_without_mutating_environment(db, monkeypatch):
    import os
    from types import SimpleNamespace
    from sc_rag import runtime, observability
    from sc_rag.settings import Settings
    from sc_rag.persistence import runs
    monkeypatch.setenv('SC_RAG_LLM_MODEL', 'deployment-model')
    settings = Settings.from_values({'SC_RAG_LLM_MODEL': 'deployment-model', 'OPENAI_API_KEY': 'current-secret'})
    monkeypatch.setattr(Settings, 'load', lambda *a: settings)
    monkeypatch.setattr(Settings, 'install_environment_defaults', lambda *a: pytest.fail('worker must not mutate environment'))
    monkeypatch.setattr(observability, 'enabled', lambda: False)
    monkeypatch.setattr(tasks, 'notify_run', lambda *a: None)
    run = db.create_run(db.create_session()['id'], 'question', 'auto')
    with db.transaction() as c:
        c.execute(runs.update().where(runs.c.id == run['id']).values(payload={'config_snapshot': {'SC_RAG_LLM_MODEL': 'pinned-model'}}))
        ident = c.execute(select(jobs.c.id)).scalar_one()
    captured = []
    def build(actual, **kwargs):
        captured.append(actual)
        return SimpleNamespace(answer=lambda *a, **kw: SimpleNamespace(model_dump=lambda **kw: {'answer': 'ok'}))
    monkeypatch.setattr(runtime, 'build_answer_service', build)
    tasks.run_job(ident, str(db.path))
    assert len(captured) == 1
    assert captured[0].values['SC_RAG_LLM_MODEL'] == 'pinned-model'
    assert captured[0].values['OPENAI_API_KEY'] == 'current-secret'
    assert captured[0].database_path == db.path
    assert os.environ['SC_RAG_LLM_MODEL'] == 'deployment-model'
    assert db.get_run(run['id'])['status'] == 'succeeded'


def test_dispatch_network_outside_transaction_and_error_is_sanitized(db, monkeypatch):
    from types import SimpleNamespace
    job(db)
    closed = []
    monkeypatch.setattr(tasks.Redis, 'from_url', lambda *a, **kw: SimpleNamespace(close=lambda: closed.append(True)))
    def unavailable(*a):
        # A second writer must succeed while dispatch is doing Redis I/O.
        with db.transaction() as c:
            c.execute(jobs.update().values(updated_at='network-probe'))
        raise ConnectionError('redis://secret:password@host')
    monkeypatch.setattr(tasks, '_rq_state', unavailable)
    assert tasks.dispatch_pending(db, SimpleNamespace(redis_url='redis://localhost')) == 0
    with db.engine.connect() as c:
        row = c.execute(select(jobs)).mappings().one()
    assert row['dispatch_state'] == 'pending'
    assert row['error'] == 'ConnectionError'
    assert closed == [True]


def test_terminal_rq_state_interrupts_even_with_fresh_heartbeat(db, monkeypatch):
    from types import SimpleNamespace
    run = db.create_run(db.create_session()['id'], 'question', 'auto')
    with db.engine.connect() as c:
        ident = c.execute(select(jobs.c.id)).scalar_one()
    claimed = tasks.claim_job(db, ident)
    monkeypatch.setattr(tasks, '_rq_state', lambda *a: 'failed')
    assert tasks.reconcile(db, SimpleNamespace(), connection=object()) == 1
    assert db.get_run(run['id'])['status'] == 'interrupted'
    assert not tasks.heartbeat(db, ident, claimed['claim_token'])


def test_wrapped_embedding_network_error_is_transient():
    from urllib.error import URLError
    try:
        try:
            raise URLError('offline')
        except URLError as error:
            raise RuntimeError('embedding request failed') from error
    except RuntimeError as error:
        assert tasks.is_transient_error(error)


@pytest.mark.parametrize('code, expected', [(400, False), (401, False), (404, False), (408, True), (429, True), (500, True), (503, True)])
def test_http_retry_classification(code, expected):
    from urllib.error import HTTPError
    cause = HTTPError('https://example.invalid', code, 'error', {}, None)
    wrapper = RuntimeError('request failed')
    wrapper.__cause__ = cause
    assert tasks.is_transient_error(wrapper) is expected


def test_format_errors_and_suppressed_causes_do_not_retry():
    assert not tasks.is_transient_error(ValueError('invalid format'))
    assert not tasks.is_transient_error(RuntimeError('timeout network retry'))
    try:
        try:
            raise ConnectionError('offline')
        except ConnectionError:
            raise RuntimeError('format invalid') from None
    except RuntimeError as error:
        assert not tasks.is_transient_error(error)


def test_qdrant_wrapped_network_failure():
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException
    assert tasks.is_transient_error(ResponseHandlingException(httpx.ConnectError('offline')))
    assert not tasks.is_transient_error(ResponseHandlingException(ValueError('malformed')))
