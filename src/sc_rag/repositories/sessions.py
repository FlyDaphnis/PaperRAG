"""Session and message queries within a caller-owned transaction."""

from sqlalchemy import select

from .schema import jobs, messages, runs, sessions, uid


def create_session(connection, title, payload):
    ident = uid()
    connection.execute(sessions.insert().values(id=ident, title=title, payload=payload or {}))
    return dict(connection.execute(select(sessions).where(sessions.c.id == ident)).mappings().one())


def list_sessions(connection):
    return [
        dict(row)
        for row in connection.execute(select(sessions).order_by(sessions.c.created_at.desc())).mappings()
    ]


def delete_session(connection, session_id):
    active_run = connection.execute(
        select(runs.c.id).where(
            runs.c.session_id == session_id,
            runs.c.status.in_(("pending", "queued", "running")),
        )
    ).first()
    if active_run is not None:
        raise ValueError("Cannot delete session with active runs")
    ids = connection.execute(select(runs.c.id).where(runs.c.session_id == session_id)).scalars().all()
    for row in connection.execute(select(jobs)).mappings():
        if row["payload"].get("run_id") in ids:
            connection.execute(jobs.delete().where(jobs.c.id == row["id"]))
    return bool(connection.execute(sessions.delete().where(sessions.c.id == session_id)).rowcount)


def list_messages(connection, session_id):
    return [
        dict(row)
        for row in connection.execute(
            select(messages).where(messages.c.session_id == session_id).order_by(messages.c.created_at)
        ).mappings()
    ]
