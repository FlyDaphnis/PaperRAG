"""SQLite ownership checks and state transitions for leased background jobs."""

from uuid import uuid4

from sqlalchemy import select

from .events import append_event
from .runs import finish_run
from .schema import jobs, now, runs


def claim_job(db, job_id):
    with db.transaction() as c:
        row = c.execute(select(jobs).where(jobs.c.id == job_id)).mappings().first()
        if row is None or row["status"] != "pending":
            return None
        token = str(uuid4())
        c.execute(
            jobs.update()
            .where(jobs.c.id == job_id)
            .values(
                status="running",
                claim_token=token,
                attempts=row["attempts"] + 1,
                heartbeat_at=now(),
                started_at=now(),
                updated_at=now(),
            )
        )
        run_id = row["payload"].get("run_id")
        if run_id:
            c.execute(
                runs.update().where(runs.c.id == run_id, runs.c.status == "pending").values(status="running")
            )
        return dict(c.execute(select(jobs).where(jobs.c.id == job_id)).mappings().one())


def heartbeat(db, job_id, token):
    with db.transaction() as c:
        return bool(
            c.execute(
                jobs.update()
                .where(jobs.c.id == job_id, jobs.c.claim_token == token, jobs.c.status == "running")
                .values(heartbeat_at=now(), updated_at=now())
            ).rowcount
        )


def owns_job(connection, job):
    if not job or job["claim_token"] is None:
        return False
    return bool(
        connection.execute(
            select(jobs.c.id).where(
                jobs.c.id == job["id"],
                jobs.c.claim_token == job["claim_token"],
                jobs.c.status == "running",
            )
        ).first()
    )


def record_event(db, job, run_id, kind, data):
    with db.transaction() as connection:
        if not owns_job(connection, job):
            return None
        return append_event(connection, run_id, kind, data)


def finish_job(db, job, result, status, error, token):
    """Commit the terminal event, answer, run and job with one ownership check."""
    with db.transaction() as connection:
        row = (
            connection.execute(
                select(jobs).where(
                    jobs.c.id == job["id"],
                    jobs.c.claim_token == (token or job["claim_token"]),
                    jobs.c.status == "running",
                )
            )
            .mappings()
            .first()
        )
        if row is None:
            return None
        run_id = row["payload"].get("run_id")
        if run_id:
            finish_run(connection, run_id, result=result, status=status, error=error)
        connection.execute(
            jobs.update()
            .where(jobs.c.id == row["id"])
            .values(
                status=status,
                error=error,
                finished_at=now(),
                updated_at=now(),
                claim_token=None,
            )
        )
        return dict(row)


def retry_ingest(db, job):
    with db.transaction() as c:
        return bool(
            c.execute(
                jobs.update()
                .where(
                    jobs.c.id == job["id"],
                    jobs.c.claim_token == job["claim_token"],
                    jobs.c.status == "running",
                )
                .values(
                    status="pending",
                    dispatch_state="pending",
                    claim_token=None,
                    heartbeat_at=None,
                    error="Transient ingest failure",
                    updated_at=now(),
                )
            ).rowcount
        )


def running_jobs(db):
    with db.engine.connect() as connection:
        return [
            dict(row) for row in connection.execute(select(jobs).where(jobs.c.status == "running")).mappings()
        ]


def recover_job(db, row, cutoff, terminal):
    with db.transaction() as connection:
        current = connection.execute(select(jobs).where(jobs.c.id == row["id"])).mappings().first()
        if not current or current["status"] != "running" or current["claim_token"] != row["claim_token"]:
            return False
        if not terminal and (current["heartbeat_at"] or current["created_at"]) >= cutoff:
            return False
        if row["queue"] == "ingest" and row["attempts"] < min(3, row["max_attempts"]):
            updates = dict(status="pending", claim_token=None, dispatch_state="pending", updated_at=now())
        else:
            status = "interrupted" if row["queue"] == "answer" else "failed"
            if run_id := row["payload"].get("run_id"):
                finish_run(connection, run_id, status=status, error="Worker lease expired")
            updates = dict(status=status, claim_token=None, finished_at=now(), error="Worker lease expired")
        connection.execute(jobs.update().where(jobs.c.id == row["id"]).values(**updates))
        return True


def pending_ids(db):
    with db.engine.connect() as connection:
        return connection.execute(select(jobs.c.id).where(jobs.c.status == "pending")).scalars().all()


def reserve_dispatch(db, identity, ticket, cutoff):
    with db.transaction() as connection:
        row = connection.execute(select(jobs).where(jobs.c.id == identity)).mappings().first()
        if not row or row["status"] != "pending":
            return None
        if row["dispatch_state"].startswith("dispatching:") and (row["dispatched_at"] or "") >= cutoff:
            return None
        connection.execute(
            jobs.update()
            .where(jobs.c.id == identity)
            .values(
                dispatch_state=ticket,
                dispatched_at=now(),
            )
        )
        return dict(row)


def finish_dispatch(db, identity, ticket, **updates):
    with db.transaction() as connection:
        connection.execute(
            jobs.update()
            .where(
                jobs.c.id == identity,
                jobs.c.dispatch_state == ticket,
            )
            .values(**updates)
        )
