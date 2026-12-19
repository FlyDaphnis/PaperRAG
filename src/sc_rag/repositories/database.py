"""SQLite connections and transaction boundaries for the public Database API."""

from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import URL

from . import events, runs, sessions


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            URL.create("sqlite", database=str(self.path)),
            connect_args={"timeout": 30, "check_same_thread": False},
        )

        @event.listens_for(self.engine, "connect")
        def configure(dbapi, connection_record):
            dbapi.execute("PRAGMA journal_mode=WAL")
            dbapi.execute("PRAGMA foreign_keys=ON")
            dbapi.execute("PRAGMA busy_timeout=30000")

    def initialize(self):
        import fcntl

        from alembic import command
        from alembic.config import Config

        config = Config()
        config.set_main_option("script_location", "sc_rag.repositories:migrations")
        lock_path = self.path.resolve().with_name(self.path.resolve().name + ".migration.lock")
        with lock_path.open("a+b") as migration_lock:
            fcntl.flock(migration_lock.fileno(), fcntl.LOCK_EX)
            try:
                with self.engine.begin() as connection:
                    config.attributes["connection"] = connection
                    command.upgrade(config, "head")
            finally:
                fcntl.flock(migration_lock.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def transaction(self):
        with self.engine.connect() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def get_row(self, table, identity):
        with self.engine.connect() as connection:
            row = connection.execute(select(table).where(table.c.id == identity)).mappings().first()
            return dict(row) if row is not None else None

    def create_session(self, title="New session", payload=None):
        with self.transaction() as connection:
            return sessions.create_session(connection, title, payload)

    def list_sessions(self):
        with self.engine.connect() as connection:
            return sessions.list_sessions(connection)

    def delete_session(self, session_id):
        with self.transaction() as connection:
            return sessions.delete_session(connection, session_id)

    def list_messages(self, session_id):
        with self.engine.connect() as connection:
            return sessions.list_messages(connection, session_id)

    def create_run(self, session_id, question, mode, idempotency_key=None, *, payload=None):
        with self.transaction() as connection:
            return runs.create_run(connection, session_id, question, mode, idempotency_key, payload)

    def finish_run(self, run_id, result=None, status="succeeded", error=None):
        with self.transaction() as connection:
            return runs.finish_run(connection, run_id, result, status, error)

    def get_run(self, run_id):
        with self.engine.connect() as connection:
            return runs.get_run(connection, run_id)

    _append_event = staticmethod(events.append_event)

    def append_event(self, run_id, kind, data):
        with self.transaction() as connection:
            return events.append_event(connection, run_id, kind, data)

    def latest_sequence(self, run_id):
        with self.engine.connect() as connection:
            return events.latest_sequence(connection, run_id)

    def list_events(self, run_id, after=0):
        with self.engine.connect() as connection:
            return events.list_events(connection, run_id, after)
