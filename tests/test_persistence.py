from concurrent.futures import ThreadPoolExecutor
import pytest


def test_history_is_bounded_completed_and_pinned(db):
    session = db.create_session()
    first = db.create_run(session['id'], 'original question', 'auto')
    db.finish_run(first['id'], {'answer':'supported answer'})
    second = db.create_run(session['id'], 'followup', 'auto', 'stable')
    assert second['payload']['history'] == [
        {'role':'user','content':'original question'},
        {'role':'assistant','content':'supported answer'}]
    third = db.create_run(session['id'], 'other pending', 'auto')
    assert third['payload']['history'] == second['payload']['history']
    assert db.create_run(session['id'], 'followup', 'auto', 'stable')['payload'] == second['payload']


def test_history_never_crosses_sessions_or_exceeds_budget(db):
    own, other = db.create_session(), db.create_session()
    for number in range(6):
        run = db.create_run(own['id'], str(number) * 1500, 'auto')
        db.finish_run(run['id'], {'answer':'a' * 2500})
    unrelated = db.create_run(other['id'], 'private other session', 'auto')
    db.finish_run(unrelated['id'], {'answer':'unrelated'})
    run = db.create_run(own['id'], 'follow-up', 'auto')
    history = run['payload']['history']
    assert len(history) <= 8
    assert sum(len(message['content']) for message in history) <= 6000
    assert all('unrelated' not in message['content'] for message in history)
    assert history[-2]['content'] == '5' * 1000
from sqlalchemy import select
from sc_rag.persistence import (
    Database,
    IdempotencyConflict,
    jobs,
    settings,
    index_versions,
    documents,
    messages,
)


@pytest.fixture
def db(tmp_path):
    db = Database(tmp_path / "state.sqlite3")
    db.initialize()
    yield db
    db.engine.dispose()


def test_submission_pins_and_is_idempotent(db):
    with db.engine.begin() as connection:
        connection.execute(index_versions.insert().values(id="index1"))
        connection.execute(
            settings.insert().values(key="active_index_version", value="index1")
        )
        connection.execute(
            documents.insert().values(paper_id="removed", deleted_at="today")
        )
    session = db.create_session()
    row = db.create_run(session["id"], "question", "answer", "key")
    assert row["index_version_id"] == "index1"
    assert row["excluded_paper_ids"] == ["removed"]
    assert db.create_run(session["id"], "question", "answer", "key")["id"] == row["id"]
    with pytest.raises(IdempotencyConflict):
        db.create_run(session["id"], "different", "answer", "key")
    with db.engine.connect() as connection:
        rows = connection.execute(select(jobs)).mappings().all()
    assert len(rows) == 1 and rows[0]["payload"]["run_id"] == row["id"]


def test_events_completion_restart_and_delete(db):
    session = db.create_session("Title")
    row = db.create_run(session["id"], "question", "answer", None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda number: db.append_event(row["id"], "progress", {"n": number}),
                range(12),
            )
        )
    assert [event_row["seq"] for event_row in db.list_events(row["id"])] == list(
        range(1, 13)
    )
    db.finish_run(row["id"], {"answer": "done"})
    db.finish_run(row["id"], {"answer": "done"})
    assert db.get_run(row["id"])["status"] == "succeeded"
    assert [event_row["kind"] for event_row in db.list_events(row["id"], after=12)] == [
        "result"
    ]
    other = Database(db.path)
    other.initialize()
    assert other.list_sessions()[0]["title"] == "Title"
    with other.engine.connect() as connection:
        assert (
            len(
                connection.execute(
                    select(messages).where(messages.c.role == "assistant")
                ).all()
            )
            == 1
        )
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
    other.engine.dispose()
    assert db.delete_session(session["id"])
    assert db.get_run(row["id"]) is None
    assert db.list_events(row["id"]) == []


def test_failed_submission_rolls_back_and_terminal_failure(db):
    with pytest.raises(KeyError):
        db.create_run("missing", "question", "answer")
    with db.engine.connect() as connection:
        assert not connection.execute(select(jobs)).all()
    session = db.create_session()
    row = db.create_run(session["id"], "question", "answer")
    db.finish_run(row["id"], status="interrupted", error="worker lost")
    assert db.get_run(row["id"])["status"] == "interrupted"
    assert db.list_events(row["id"])[0]["data"]["message"] == "worker lost"
    assert len(db.list_messages(session["id"])) == 1


@pytest.mark.parametrize("status", ["failed", "interrupted", "cancelled"])
def test_terminal_failures_emit_error_contract(db, status):
    session = db.create_session()
    run = db.create_run(session["id"], "question", "answer")
    db.finish_run(run["id"], status=status, error="Safe failure message")
    event = db.list_events(run["id"])[0]
    assert event["kind"] == "error"
    assert event["data"] == {"message": "Safe failure message", "status": status}


@pytest.mark.parametrize("status", ["pending", "running"])
def test_delete_rejects_active_run_without_removing_data(db, status):
    from sc_rag.persistence import runs

    session = db.create_session()
    run = db.create_run(session["id"], "question", "answer")
    with db.engine.begin() as connection:
        connection.execute(
            runs.update().where(runs.c.id == run["id"]).values(status=status)
        )
    with pytest.raises(ValueError, match="active runs"):
        db.delete_session(session["id"])
    assert db.get_run(run["id"]) is not None
    assert len(db.list_messages(session["id"])) == 1
    with db.engine.connect() as connection:
        assert len(connection.execute(select(jobs)).all()) == 1


def test_run_persists_configuration_snapshot(db):
    session = db.create_session()
    snapshot = {"parser": "local", "answer_timeout": 120}
    run = db.create_run(
        session["id"], "question", "answer", payload={"config": snapshot}
    )
    snapshot["parser"] = "changed"
    assert db.get_run(run["id"])["payload"]["config"]["parser"] == "local"


def test_processes_initialize_empty_database_concurrently(tmp_path):
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    database_path = tmp_path / "concurrent.sqlite3"
    startup_script = """
import sys
from pathlib import Path
from sc_rag.persistence import Database

database = Database(Path(sys.argv[1]))
try:
    print("ready", flush=True)
    sys.stdin.readline()
    database.initialize()
    database.create_session("Concurrent startup")
finally:
    database.engine.dispose()
"""
    processes = []
    try:
        for number in range(4):
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-c", startup_script, str(database_path)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        with ThreadPoolExecutor(max_workers=4) as executor:
            ready_lines = [
                executor.submit(process.stdout.readline) for process in processes
            ]
            assert [future.result(timeout=20).strip() for future in ready_lines] == [
                "ready"
            ] * 4
        for process in processes:
            process.stdin.write("start\n")
            process.stdin.flush()
        outcomes = [process.communicate(timeout=30) for process in processes]
        assert [process.returncode for process in processes] == [0] * 4, outcomes
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5)
    database = Database(database_path)
    try:
        database.initialize()
        assert len(database.list_sessions()) == 4
        with database.engine.connect() as connection:
            assert connection.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).all() == [("0002",)]
            assert connection.exec_driver_sql("PRAGMA integrity_check").scalar() == "ok"
    finally:
        database.engine.dispose()
