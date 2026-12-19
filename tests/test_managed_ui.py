from pathlib import Path


def test_two_turns_are_one_chat_timeline_with_single_composer(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'ui'))
    import managed
    messages = [
        {'id':'u1', 'role':'user', 'run_id':'r1', 'content':'问题一'},
        {'id':'a1', 'role':'assistant', 'run_id':'r1', 'content':'答案一'},
        {'id':'u2', 'role':'user', 'run_id':'r2', 'content':'问题二'},
        {'id':'a2', 'role':'assistant', 'run_id':'r2', 'content':'答案二'},
    ]
    def request(client, method, path, **kwargs):
        if path == '/runs/r2':
            return {'session_id':'s','status':'succeeded','result':{'answer':'答案二'}}
        return messages if path.endswith('/messages') else []
    monkeypatch.setenv('SC_RAG_MANAGED', 'true')
    monkeypatch.setattr(managed.Client, 'request', request)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'ui/app.py')
    app.query_params['run_id'] = 'r2'
    app.run()
    assert not app.exception
    assert [bubble.name for bubble in app.chat_message] == ['user','assistant','user','assistant']
    assert [bubble.markdown[0].value for bubble in app.chat_message] == ['问题一','答案一','问题二','答案二']
    assert len(app.chat_input) == 1
    assert len(app.text_area) == 0


def test_streamed_draft_is_removed_and_history_does_not_duplicate_final(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'ui'))
    import managed
    finished = [False]
    def request(client, method, path, **kwargs):
        if path == '/runs/r':
            return {'session_id':'s', 'status':'running'}
        if path.endswith('/messages') and finished[0]:
            return [{'id':'m','role':'assistant','run_id':'r','content':'最终答案','payload':{}}]
        return []
    def stream(*args, **kwargs):
        yield 1, 'delta', {'text':'尚未校验的草稿'}
        finished[0] = True
        yield 2, 'result', {'answer':'最终答案', 'claims':[]}
    monkeypatch.setenv('SC_RAG_MANAGED', 'true')
    monkeypatch.setattr(managed.Client, 'request', request)
    monkeypatch.setattr(managed, 'stream_run', stream)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'ui/app.py')
    app.query_params['run_id'] = 'r'
    for _ in range(2):
        app.run()
        assert not app.exception
        text = [element.value for element in app.markdown]
        assert text.count('最终答案') == 1
        assert not any('尚未校验的草稿' in value for value in text)
from ui.managed import apply_event, restore_run, managed_enabled


def test_managed_opt_in():
    assert managed_enabled({"SC_RAG_MANAGED": "true"})
    assert not managed_enabled({})
    assert not managed_enabled({"SC_RAG_MANAGED": "false"})


def test_events_deduplicate_and_surface_failure():
    state = {}
    assert apply_event(state, 1, "step", {"action": "retrieve"})
    assert not apply_event(state, 1, "step", {"action": "retrieve"})
    assert len(state["steps"]) == 1
    assert apply_event(state, 2, "error", {"message": "Worker interrupted"})
    assert state["error"] == "Worker interrupted"
    assert state["cursor"] == 2


def test_restore_only_reads_existing_run():
    calls = []

    def request(method, path, payload=None):
        calls.append((method, path))
        return {
            "id": "run1",
            "session_id": "session1",
            "status": "succeeded",
            "result": {"answer": "saved"},
        }

    state = restore_run(request, "run1")
    assert calls == [("GET", "/runs/run1")]
    assert state["result"]["answer"] == "saved"
    assert state["session_id"] == "session1"


def test_refresh_restores_run_without_submission(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ui"))
    import managed

    calls = []

    def request(client, method, path, payload=None, **kwargs):
        calls.append((method, path))
        if path in ("/documents", "/sessions") or path.endswith("/messages"):
            return []
        return {
            "id": "run1",
            "session_id": "session1",
            "status": "succeeded",
            "result": {"answer": "Recovered answer"},
        }

    monkeypatch.setenv("SC_RAG_MANAGED", "true")
    monkeypatch.setattr(managed.Client, "request", request)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/app.py")
    app.query_params["run_id"] = "run1"
    app.run()
    assert not app.exception
    assert any(element.value == "Recovered answer" for element in app.markdown)
    app.run()
    assert not app.exception
    assert all(method == "GET" for method, path in calls)
    assert app.query_params["session_id"] == "session1"


def test_legacy_ui_without_managed_controls(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("SC_RAG_MANAGED", raising=False)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/app.py").run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Grounded Q&A", "Literature Review"]
    assert not app.sidebar.button


def test_pending_run_streams_and_refresh_does_not_resubmit(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ui"))
    import managed

    calls = []

    def request(client, method, path, payload=None, **kwargs):
        calls.append((method, path))
        if path in ("/documents", "/sessions") or path.endswith("/messages"):
            return []
        return {"id": "run1", "session_id": "session1", "status": "running"}

    def stream(api_url, run_id, after=0):
        yield 1, "step", {
            "action": "retrieve",
            "status": "running",
            "detail": "检索证据",
        }
        yield 1, "step", {
            "action": "retrieve",
            "status": "running",
            "detail": "检索证据",
        }
        yield 2, "error", {"message": "任务中断"}

    monkeypatch.setenv("SC_RAG_MANAGED", "true")
    monkeypatch.setattr(managed.Client, "request", request)
    monkeypatch.setattr(managed, "stream_run", stream)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/app.py")
    app.query_params["run_id"] = "run1"
    app.run()
    assert not app.exception
    assert app.error[0].value == "任务中断"
    assert len(app.session_state["managed-run-run1"]["steps"]) == 1
    assert app.code[0].value == "检索证据 · 执行中  |  retrieve · running · 检索证据"
    app.run()
    assert not app.exception
    assert all(method == "GET" for method, path in calls)


def test_document_jobs_and_historical_citations(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ui"))
    import managed

    def request(client, method, path, payload=None, **kwargs):
        if path == "/documents":
            return [
                {
                    "id": "document1",
                    "filename": "paper.pdf",
                    "status": "pending",
                    "jobs": [
                        {
                            "status": "failed",
                            "dispatch_state": "pending",
                            "error": "解析失败",
                        }
                    ],
                }
            ]
        if path.endswith("/messages"):
            return [
                {
                    "id": "message1",
                    "role": "assistant",
                    "content": "历史回答[Paper, PDF p.2]",
                    "payload": {
                        "agent_trace": {
                            "task_type": "paper_lookup",
                            "plan": ["retrieve_evidence"],
                            "steps": [{"action": "retrieve", "status": "succeeded", "detail": "initial_hits=3"}],
                            "stop_reason": "answer_completed",
                        },
                        "claims": [
                            {
                                "text": "可审计事实",
                                "citations": [
                                    {
                                        "alias": "Paper",
                                        "page": 2,
                                        "span_id": "span1",
                                        "chunk_id": "chunk1",
                                        "excerpt": "原文证据",
                                    }
                                ],
                            }
                        ]
                    },
                }
            ]
        return []

    monkeypatch.setenv("SC_RAG_MANAGED", "true")
    monkeypatch.setattr(managed.Client, "request", request)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/app.py")
    app.query_params["session_id"] = "session1"
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox[0].options == ["pymupdf", "weknora"]
    assert any("派发：pending" in caption.value for caption in app.caption)
    assert any(error.value == "解析失败" for error in app.error)
    assert any(expander.label == "Paper · PDF p.2 · span1" for expander in app.expander)
    assert any(element.value == "原文证据" for element in app.markdown)
    assert app.chat_message[0].markdown[0].value == r"历史回答:small[:gray[\[Paper, PDF p.2\]]]"
    assert any("回答已完成 (answer_completed)" in caption.value for caption in app.caption)
    assert "检索证据 · 成功 · 初始命中 3" in app.code[0].value
    assert "retrieve · succeeded · initial_hits=3" in app.code[0].value


def test_citation_formatting_preserves_markdown_and_user_brackets():
    from ui.presentation import answer_markdown

    text = "**结论**[1] [原文](https://example.org) [E2.S4][A_B, PDF p.9]（PDF p.2、3）"
    assert answer_markdown(text) == (
        r"**结论**[1] [原文](https://example.org) :small[:gray[\[E2.S4\]]]"
        r":small[:gray[\[A\_B, PDF p.9\]]]:small[:gray[（PDF p.2、3）]]"
    )


def test_exploration_budget_is_distinct_from_answer_completion():
    from ui.presentation import step_line

    step = {"action": "stop_exploration", "status": "succeeded", "detail": "context_budget;rounds=4;calls=6"}
    line = step_line(step)
    assert "结束工具探索 · 探索上下文已满 · 调用次数 6" in line
    assert "stop_exploration · succeeded · context_budget;rounds=4;calls=6" in line
    assert step_line({"action": "future_event", "status": "new"}) == "future_event · new"
