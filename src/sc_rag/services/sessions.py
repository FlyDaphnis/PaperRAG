"""Session history display and submission of snapshot-bound answer jobs."""

from ..repositories.indexes import deleted_papers
from ..repositories.sessions import list_messages


def history(database, session_id):
    with database.engine.connect() as connection:
        rows = list_messages(connection, session_id)
        deleted = deleted_papers(connection)
    result = []
    for row in rows:
        item = dict(row)
        cited = {
            citation.get("paper_id")
            for claim in (item["payload"] or {}).get("claims", [])
            for citation in claim.get("citations", [])
        }
        item["deleted_source_paper_ids"] = sorted(cited & deleted)
        result.append(item)
    return result


def submit_run(database, settings, session_id, request, idempotency_key=None):
    return database.create_run(
        session_id,
        request.question,
        request.mode.value,
        idempotency_key,
        payload={"config_snapshot": settings.public_snapshot()},
    )
