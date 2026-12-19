"""Read the active corpus and its visibility rules inside the same SQLite snapshot."""

from pathlib import Path

from sqlalchemy import select

from .database import Database
from .schema import documents, index_versions, settings


def active_version(database):
    with database.engine.connect() as connection:
        return connection.execute(
            select(settings.c.value).where(settings.c.key == "active_index_version")
        ).scalar()


def snapshot_payload(database_path, version_id):
    database = Database(database_path)
    try:
        with database.engine.connect() as connection:
            return connection.execute(
                select(index_versions.c.payload).where(index_versions.c.id == version_id)
            ).scalar_one()
    finally:
        database.engine.dispose()


def deleted_papers(connection):
    return set(
        connection.execute(select(documents.c.paper_id).where(documents.c.deleted_at.is_not(None))).scalars()
    )


def capture_active_index(database):
    """Hold the SQLite transaction until both files and exclusions have been read."""
    with database.transaction() as connection:
        active = connection.execute(
            select(settings.c.value).where(settings.c.key == "active_index_version")
        ).scalar()
        if active is None:
            return None
        payload = connection.execute(
            select(index_versions.c.payload).where(index_versions.c.id == active)
        ).scalar_one()
        chunks_path = Path(payload["chunks_path"])
        chunk_text = chunks_path.read_text(encoding="utf-8")
        parent_path = chunks_path.with_name("parents.jsonl")
        parent_text = parent_path.read_text(encoding="utf-8") if parent_path.exists() else ""
        return chunk_text, parent_text, deleted_papers(connection)
