"""Shared managed API dependencies and synchronous answer compatibility."""

import time
from functools import lru_cache

from fastapi import APIRouter, HTTPException

from ..repositories.database import Database
from ..services.sessions import submit_run
from ..settings import Settings

router = APIRouter()


@lru_cache(maxsize=1)
def get_settings():
    return Settings.load()


@lru_cache(maxsize=1)
def get_database():
    database = Database(get_settings().database_path)
    database.initialize()
    return database


def dispatch():
    from ..workers.dispatch import dispatch_pending

    try:
        dispatch_pending(get_database(), get_settings())
    except Exception:
        pass


def managed_enabled():
    return get_settings().values.get("SC_RAG_MANAGED", "false").lower() == "true"


def submit_compat(request):
    session = get_database().create_session(request.question[:80])
    run = submit_run(get_database(), get_settings(), session["id"], request)
    dispatch()
    return run


def wait_result(run_id):
    deadline = time.monotonic() + get_settings().answer_timeout + 30
    while time.monotonic() < deadline:
        run = get_database().get_run(run_id)
        if run["status"] == "succeeded":
            return run["result"]
        if run["status"] in ("failed", "interrupted", "cancelled"):
            raise HTTPException(503, {"message": "问答任务未完成", "run_id": run_id, "status": run["status"]})
        time.sleep(0.2)
    raise HTTPException(504, {"message": "等待超时，任务可按运行 ID 查询", "run_id": run_id})


def require_row(table, identity):
    row = get_database().get_row(table, identity)
    if row is None:
        raise HTTPException(404, "Not found")
    return row


def document_service():
    from ..services.documents import DocumentService

    return DocumentService(get_database(), get_settings())
