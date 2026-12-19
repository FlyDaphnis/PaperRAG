"""Exercise process entry points and transaction boundaries after the backend split."""

import subprocess
import sys

import pytest
from rq.utils import import_attribute
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from sc_rag import tasks
from sc_rag.repositories.database import Database
from sc_rag.repositories.schema import jobs, runs
from sc_rag.workers import dispatch


@pytest.fixture
def database(tmp_path):
    database = Database(tmp_path / "business.sqlite")
    database.initialize()
    try:
        yield database
    finally:
        database.engine.dispose()


def test_queued_jobs_and_worker_cli_remain_addressable():
    assert import_attribute("sc_rag.tasks.run_job") is dispatch.run_job
    result = subprocess.run(
        [sys.executable, "-m", "sc_rag.workers", "--help"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    assert "{answer,ingest,dispatch}" in result.stdout


def test_repository_import_does_not_boot_api_or_workers():
    subprocess.run(
        [sys.executable, "-c", """
import sys
from sc_rag.persistence import Database, metadata
from sc_rag.repositories import database, schema
assert Database is database.Database
assert metadata is schema.metadata
assert not {"sc_rag.api", "sc_rag.workers", "sc_rag.answering"} & sys.modules.keys()
"""],
        check=True, timeout=15,
    )


def test_failed_job_update_rolls_back_run_message_and_terminal_event(database):
    session = database.create_session()
    run = database.create_run(session["id"], "What is measured?", "auto")
    with database.engine.connect() as connection:
        job_id = connection.execute(select(jobs.c.id)).scalar_one()
    job = tasks.claim_job(database, job_id)
    database.append_event(run["id"], "step", {"action": "retrieve"})
    with database.transaction() as connection:
        connection.exec_driver_sql("""
            CREATE TRIGGER reject_completion BEFORE UPDATE OF status ON jobs
            WHEN NEW.status = 'succeeded'
            BEGIN SELECT RAISE(ABORT, 'test rollback'); END
        """)

    with pytest.raises(IntegrityError, match="test rollback"):
        tasks.complete_job(database, job, result={"answer": "draft"})
    assert database.get_run(run["id"])["status"] == "running"
    assert database.get_row(jobs, job_id)["claim_token"] == job["claim_token"]
    assert [item["role"] for item in database.list_messages(session["id"])] == ["user"]
    assert [item["kind"] for item in database.list_events(run["id"])] == ["step"]

    with database.transaction() as connection:
        connection.exec_driver_sql("DROP TRIGGER reject_completion")
    assert tasks.complete_job(database, job, result={"answer": "final"})
    assert not tasks.complete_job(database, job, result={"answer": "duplicate"})
    assert [item["kind"] for item in database.list_events(run["id"])] == ["step", "result"]
    assert [item["role"] for item in database.list_messages(session["id"])] == ["user", "assistant"]


def test_queued_session_is_protected_inside_delete_transaction(database):
    session = database.create_session()
    run = database.create_run(session["id"], "question", "auto")
    with database.transaction() as connection:
        connection.execute(runs.update().where(runs.c.id == run["id"]).values(status="queued"))
    with pytest.raises(ValueError, match="active runs"):
        database.delete_session(session["id"])
    assert database.get_run(run["id"])["status"] == "queued"
