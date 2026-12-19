from types import SimpleNamespace

import pytest
from sqlalchemy import select

from sc_rag import tasks, runtime, observability
from sc_rag.persistence import Database, jobs, runs
from sc_rag.settings import Settings
from ui.managed import apply_event, restore_run


@pytest.mark.parametrize("answer", ["修复后的回答", "证据不足，无法回答"])
def test_replay_deduplicates_and_final_replaces_draft(answer):
    state = {"cursor": 0}
    frames = [(1, "delta", {"text": "草稿", "draft": True}),
              (2, "delta", {"text": "内容", "draft": True}),
              (3, "warning", {"message": "草稿已截断"})]
    for frame in frames + frames:
        apply_event(state, *frame)
    assert state["draft"] == "草稿内容"
    assert len(state["warnings"]) == 1
    apply_event(state, 4, "result", {"answer": answer})
    assert "draft" not in state
    assert state["result"]["answer"] == answer


def test_failed_refresh_replays_draft_from_zero():
    state = restore_run(lambda *a: {"session_id": "s", "status": "failed"}, "r")
    assert state["cursor"] == 0 and state["needs_replay"]
    apply_event(state, 1, "delta", {"text": "未验证"})
    apply_event(state, 2, "error", {"message": "失败"})
    assert state["draft"] == "未验证"
    assert state["error"] == "失败"


@pytest.mark.parametrize("lose_claim", [False, True])
def test_worker_pinned_history_committed_deltas_and_fencing(tmp_path, monkeypatch, lose_claim):
    db = Database(tmp_path / "draft.sqlite")
    db.initialize()
    run = db.create_run(db.create_session()["id"], "question", "auto")
    history = [{"role": "user", "content": "pinned"}]
    with db.transaction() as c:
        c.execute(runs.update().where(runs.c.id == run["id"]).values(payload={"history": history}))
        ident = c.execute(select(jobs.c.id)).scalar_one()
    settings = Settings.load()
    monkeypatch.setattr(Settings, "load", lambda *a: settings)
    monkeypatch.setattr(observability, "enabled", lambda: False)
    notified = []
    def notify(*args):
        # A different connection must already see the committed event.
        notified.append(db.list_events(run["id"]))
    monkeypatch.setattr(tasks, "notify_run", notify)
    def answer(*args, on_step=None, on_delta=None, history=None):
        assert history == [{"role": "user", "content": "pinned"}]
        on_delta("first")
        if lose_claim:
            with db.transaction() as c:
                c.execute(jobs.update().where(jobs.c.id == ident).values(claim_token="replacement"))
        on_delta("second")
        return SimpleNamespace(model_dump=lambda **kw: {"answer": "validated"})
    monkeypatch.setattr(runtime, "build_answer_service", lambda *a, **kw: SimpleNamespace(answer=answer))
    tasks.run_job(ident, str(db.path))
    deltas = [e for e in db.list_events(run["id"]) if e["kind"] == "delta"]
    assert [e["data"] for e in deltas] == [
        {"text": text, "draft": True} for text in (["first"] if lose_claim else ["first", "second"])]
    assert notified[0][-1]["data"] == {"text": "first", "draft": True}
    db.engine.dispose()
