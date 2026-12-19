"""Ordered SSE event storage. Callers supply the transaction for atomic finalization."""

from sqlalchemy import func, select

from .schema import events, uid


def latest_sequence(connection, run_id):
    return connection.execute(select(func.max(events.c.seq)).where(events.c.run_id == run_id)).scalar() or 0


def append_event(connection, run_id, kind, data):
    seq = latest_sequence(connection, run_id) + 1
    ident = uid()
    connection.execute(events.insert().values(id=ident, run_id=run_id, seq=seq, kind=kind, data=data))
    return dict(connection.execute(select(events).where(events.c.id == ident)).mappings().one())


def list_events(connection, run_id, after=0):
    return [
        dict(row)
        for row in connection.execute(
            select(events).where(events.c.run_id == run_id, events.c.seq > after).order_by(events.c.seq)
        ).mappings()
    ]
