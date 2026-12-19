"""Deliver SQLite outbox records to RQ and reconcile expired worker leases."""

from datetime import datetime, timezone, timedelta
from uuid import uuid4

from redis import Redis
from rq import Queue
from rq.job import Job
from rq.exceptions import NoSuchJobError

from ..repositories import jobs
from ..repositories.jobs import claim_job, heartbeat, retry_ingest as _retry
from ..repositories.schema import now
from .execution import execute_job
from .retry import is_transient_error

LEASE_SECONDS = 90


def notify_run(settings, run_id, sequence="updated"):
    """Best-effort wakeup after commit; subscribers reread SQLite."""
    try:
        connection = Redis.from_url(settings.redis_url, socket_connect_timeout=0.2, socket_timeout=0.2)
        try:
            connection.publish(f"sc_rag:run:{run_id}", str(sequence))
        finally:
            connection.close()
    except Exception:
        pass


def complete_job(db, job, result=None, status="succeeded", error=None, token=None, settings=None):
    row = jobs.finish_job(db, job, result, status, error, token)
    if row is None:
        return False
    if settings is not None and row["payload"].get("run_id"):
        notify_run(settings, row["payload"]["run_id"])
    return True


def _rq_state(connection, identity):
    try:
        state = Job.fetch(identity, connection=connection).get_status(refresh=True)
        return getattr(state, "value", state)
    except NoSuchJobError:
        return None


def reconcile(db, settings, connection=None):
    if connection is None:
        connection = Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
        try:
            return reconcile(db, settings, connection)
        finally:
            connection.close()
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=LEASE_SECONDS)).isoformat()
    count = 0
    for row in jobs.running_jobs(db):
        terminal = False
        try:
            terminal = _rq_state(connection, row["id"]) in ("failed", "stopped", "canceled", "finished")
        except Exception:
            pass
        if not terminal and (row["heartbeat_at"] or row["started_at"] or row["created_at"]) >= cutoff:
            continue
        if jobs.recover_job(db, row, cutoff, terminal):
            count += 1
            if run_id := row["payload"].get("run_id"):
                notify_run(settings, run_id)
    return count


def _enqueue(connection, row, settings, database_path):
    identity = row["id"]
    state = _rq_state(connection, identity)
    if state in ("queued", "started", "deferred", "scheduled"):
        return False
    if state is not None:
        Job.fetch(identity, connection=connection).delete()
    Queue(row["queue"], connection=connection).enqueue_call(
        func="sc_rag.tasks.run_job",
        args=(identity, str(database_path)),
        kwargs={"env_file": settings.values.get("SC_RAG_ENV_FILE")},
        job_id=identity,
        timeout=settings.answer_timeout if row["queue"] == "answer" else settings.ingest_timeout,
        result_ttl=0,
        failure_ttl=86400,
    )
    return True


def dispatch_pending(db, settings):
    connection = Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
    count = 0
    try:
        reconcile(db, settings, connection)
        for identity in jobs.pending_ids(db):
            ticket = "dispatching:" + str(uuid4())
            cutoff = (datetime.now(timezone.utc) - timedelta(seconds=LEASE_SECONDS)).isoformat()
            row = jobs.reserve_dispatch(db, identity, ticket, cutoff)
            if row is None:
                continue
            try:
                if _enqueue(connection, row, settings, db.path):
                    count += 1
                updates = dict(dispatch_state="sent", dispatched_at=now(), error=None)
            except Exception as exc:
                updates = dict(dispatch_state="pending", error=type(exc).__name__)
            jobs.finish_dispatch(db, identity, ticket, **updates)
        return count
    finally:
        connection.close()


def run_job(job_id, database_path, env_file=None):
    """Keep the serialized RQ entry point stable for previously submitted jobs."""
    execute_job(job_id, database_path, env_file, complete=complete_job, notify=notify_run)
