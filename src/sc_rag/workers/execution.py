"""Execute a claimed job, persist progress and release worker resources."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread

from ..models import AnswerMode
from ..repositories.database import Database
from ..repositories.jobs import claim_job, heartbeat, record_event, retry_ingest
from ..settings import Settings
from .retry import is_transient_error


@contextmanager
def _lease(db, job):
    stopped = Event()

    def pulse():
        while not stopped.wait(15):
            try:
                if not heartbeat(db, job["id"], job["claim_token"]):
                    return
            except Exception:
                return

    thread = Thread(target=pulse, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(timeout=5)


def _callbacks(db, job, settings, run_id, notify):
    def emit(kind, data):
        event = record_event(db, job, run_id, kind, data)
        if event is not None:
            notify(settings, run_id, event["seq"])

    def progress(step):
        emit("step", step.model_dump(mode="json"))
        if step.status == "truncated":
            emit("warning", {"message": "回答被截断或连接中断，草稿未完成校验。", "reason": step.detail})

    def delta(text):
        if text:
            emit("delta", {"text": text, "draft": True})

    return progress, delta


def _answer(db, job, settings, run, complete, notify):
    from ..observability import execution_context, observation
    from ..services.runtime import build_answer_service, close_answer_service

    progress, delta = _callbacks(db, job, settings, run["id"], notify)
    with (
        execution_context(
            session_id=run["session_id"],
            run_id=run["id"],
            job_id=job["id"],
            index_version=run["index_version_id"],
            prompt_version=run["payload"].get("prompt_snapshot", {}).get("version"),
        ),
        observation("run"),
    ):
        service = build_answer_service(
            settings,
            index_version_id=run["index_version_id"],
            excluded_paper_ids=run["excluded_paper_ids"],
        )
        try:
            service.prompt_snapshot = run["payload"].get("prompt_snapshot")
            result = service.answer(
                run["question"],
                AnswerMode(run["mode"]),
                on_step=progress,
                on_delta=delta,
                history=run["payload"].get("history", []),
            ).model_dump(mode="json")
            complete(db, job, result=result, settings=settings)
        finally:
            try:
                close_answer_service(service)
            except Exception:
                pass


def _ingest(db, job, settings, complete):
    from ..services.documents import DocumentService
    from ..observability import execution_context, observation

    with (
        execution_context(
            job_id=job["id"],
            index_version=job["payload"].get("index_version_id"),
            parser=job["payload"].get("parser", settings.parser),
        ),
        observation("ingest"),
    ):
        DocumentService(db, settings).execute(job["id"], claim_token=job["claim_token"])
        complete(db, job, settings=settings)


def _execute_claimed(db, job, settings, complete, notify):
    try:
        if job["queue"] == "answer":
            run = db.get_run(job["payload"]["run_id"])
            snapshot = run["payload"].get("config_snapshot")
            if snapshot is not None:
                settings = replace(settings.with_snapshot(snapshot), database_path=db.path)
            _answer(db, job, settings, run, complete, notify)
        else:
            _ingest(db, job, settings, complete)
    except Exception as error:
        if (
            job["queue"] == "ingest"
            and is_transient_error(error)
            and job["attempts"] < min(3, job["max_attempts"])
        ):
            retry_ingest(db, job)
        else:
            complete(db, job, status="failed", error=type(error).__name__, settings=settings)


def execute_job(job_id, database_path, env_file, *, complete, notify):
    from ..observability import shutdown_observability

    settings = replace(Settings.load(Path(env_file) if env_file else None), database_path=Path(database_path))
    db = Database(Path(database_path))
    try:
        job = claim_job(db, job_id)
        if job is None:
            return
        try:
            with _lease(db, job):
                _execute_claimed(db, job, settings, complete, notify)
        finally:
            shutdown_observability()
    finally:
        db.engine.dispose()
