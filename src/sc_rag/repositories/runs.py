"""Record a question, its pinned inputs and outbox job in one transaction."""

from sqlalchemy import select

from .events import append_event
from .prompts import snapshot as prompt_snapshot
from .schema import documents, jobs, messages, now, runs, sessions, settings, uid


class IdempotencyConflict(ValueError):
    pass


def get_run(connection, run_id):
    row = connection.execute(select(runs).where(runs.c.id == run_id)).mappings().first()
    return dict(row) if row else None


def _previous_run(connection, session_id, key, question, mode):
    previous = (
        connection.execute(select(runs).where(runs.c.session_id == session_id, runs.c.idempotency_key == key))
        .mappings()
        .first()
    )
    if previous is None:
        return None
    if previous["question"] != question or previous["mode"] != mode:
        raise IdempotencyConflict("Idempotency key already used with different input")
    return dict(previous)


def _recent_history(connection, session_id):
    previous_runs = connection.execute(
        select(runs)
        .where(runs.c.session_id == session_id, runs.c.status == "succeeded")
        .order_by(runs.c.created_at.desc(), runs.c.id.desc())
        .limit(4)
    ).mappings()
    history = []
    used = 0
    for prior in previous_runs:
        question_text = prior["question"][:1000]
        answer_text = (prior["result"] or {}).get("answer", "")[:2000]
        if used + len(question_text) + len(answer_text) > 6000:
            break
        history[0:0] = [
            {"role": "user", "content": question_text},
            {"role": "assistant", "content": answer_text},
        ]
        used += len(question_text) + len(answer_text)
    return history


def create_run(connection, session_id, question, mode, idempotency_key, payload):
    if idempotency_key is not None:
        previous = _previous_run(connection, session_id, idempotency_key, question, mode)
        if previous:
            return previous
    if not connection.execute(select(sessions.c.id).where(sessions.c.id == session_id)).first():
        raise KeyError(session_id)
    active = connection.execute(
        select(settings.c.value).where(settings.c.key == "active_index_version")
    ).scalar()
    excluded = (
        connection.execute(select(documents.c.paper_id).where(documents.c.deleted_at.is_not(None)))
        .scalars()
        .all()
    )
    run_payload = {
        **(payload or {}),
        "history": _recent_history(connection, session_id),
        "prompt_snapshot": prompt_snapshot(connection),
    }
    ident = uid()
    connection.execute(
        runs.insert().values(
            id=ident,
            payload=run_payload,
            session_id=session_id,
            question=question,
            mode=mode,
            idempotency_key=idempotency_key,
            index_version_id=active,
            excluded_paper_ids=[paper_id for paper_id in excluded if paper_id],
        )
    )
    connection.execute(
        messages.insert().values(session_id=session_id, run_id=ident, role="user", content=question)
    )
    connection.execute(
        jobs.insert().values(
            queue="answer",
            kind="answer",
            payload={"run_id": ident},
            max_attempts=1,
        )
    )
    return get_run(connection, ident)


def _save_answer(connection, row, result):
    content = (
        result
        if isinstance(result, str)
        else str((result or {}).get("answer", (result or {}).get("text", "")))
    )
    connection.execute(
        messages.insert().values(
            session_id=row["session_id"],
            run_id=row["id"],
            role="assistant",
            content=content,
            payload=(result if isinstance(result, dict) else {"answer": result}),
        )
    )


def finish_run(connection, run_id, result=None, status="succeeded", error=None):
    terminal = ("succeeded", "failed", "interrupted", "cancelled")
    if status not in terminal:
        raise ValueError("Invalid terminal status")
    row = get_run(connection, run_id)
    if row is None:
        raise KeyError(run_id)
    if row["status"] in terminal:
        return row
    if status == "succeeded":
        _save_answer(connection, row, result)
    connection.execute(
        runs.update()
        .where(runs.c.id == run_id)
        .values(status=status, result=result, error=error, updated_at=now())
    )
    append_event(
        connection,
        run_id,
        "result" if status == "succeeded" else "error",
        (result if status == "succeeded" else {"message": error, "status": status}),
    )
    return get_run(connection, run_id)
