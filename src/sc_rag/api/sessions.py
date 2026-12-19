"""Sessions, run submission, job status and replayable event streams."""

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..durable_events import event_stream
from ..models import AnswerRequest
from ..repositories.runs import IdempotencyConflict
from ..repositories.schema import jobs, runs, sessions
from ..services.sessions import history, submit_run
from . import managed

router = APIRouter()


class SessionInput(BaseModel):
    title: str = Field(default="新会话", min_length=1, max_length=200)


@router.post("/sessions", status_code=201)
def create_session(request: SessionInput):
    return managed.get_database().create_session(request.title)


@router.get("/sessions")
def list_sessions():
    return managed.get_database().list_sessions()


@router.get("/sessions/{session_id}/messages")
def session_messages(session_id: str):
    database = managed.get_database()
    managed.require_row(sessions, session_id)
    return history(database, session_id)


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    try:
        deleted = managed.get_database().delete_session(session_id)
    except ValueError:
        raise HTTPException(409, "Cannot delete a session with an active run") from None
    if not deleted:
        raise HTTPException(404, "Not found")
    return {"deleted": True}


@router.post("/sessions/{session_id}/runs", status_code=202)
def create_run(session_id: str, request: AnswerRequest, idempotency_key: str | None = Header(default=None)):
    managed.require_row(sessions, session_id)
    if idempotency_key is not None and (not idempotency_key or len(idempotency_key) > 200):
        raise HTTPException(422, "Invalid idempotency key")
    try:
        result = submit_run(
            managed.get_database(), managed.get_settings(), session_id, request, idempotency_key
        )
    except IdempotencyConflict:
        raise HTTPException(409, "Idempotency key already used for different input") from None
    managed.dispatch()
    return result


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    return managed.require_row(runs, run_id)


@router.get("/runs/{run_id}/events")
def run_events(
    run_id: str, after: int = Query(default=0, ge=0), last_event_id: str | None = Header(default=None)
):
    managed.require_row(runs, run_id)
    try:
        cursor = int(last_event_id) if last_event_id is not None else after
        if cursor < 0:
            raise ValueError()
    except ValueError:
        raise HTTPException(422, "Invalid event cursor") from None
    latest = managed.get_database().latest_sequence(run_id)
    if cursor > latest:
        raise HTTPException(422, "Event cursor is beyond this run")
    return StreamingResponse(
        event_stream(managed.get_database(), run_id, cursor, managed.get_settings().redis_url),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    row = managed.require_row(jobs, job_id)
    row.pop("claim_token", None)
    return row
