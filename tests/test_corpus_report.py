import json
from types import SimpleNamespace

import pytest

from sc_rag.answering import GroundedAnswerService
from sc_rag.tool_agent import extract_exhaustive_term
from sc_rag.models import AnswerMode


@pytest.mark.parametrize(
    "q",
    [
        "有多少篇论文提到了 OpenPCDet，并返回所有命中内容和来源",
        "有多少篇论文提到了 OpenPCDet？",
        "OpenPCDet 在多少篇论文中出现过？",
        "哪些论文提及了“OpenPCDet”？",
        "请帮我返回所有包含 OpenPCDet 的内容并给出来源论文。",
        "How many papers mention OpenPCDet?",
    ],
)
def test_count_variants(q):
    assert extract_exhaustive_term(q) == "OpenPCDet"


def test_no_literal_for_topic():
    assert extract_exhaustive_term("关于激光雷达安全测试的论文有几篇？") is None


class Corpus:
    def __init__(self):
        self.calls = []

    def search_fulltext(self, term, offset, limit):
        assert term == "OpenPCDet"
        self.calls.append("search_fulltext")
        text = "Models were built using OpenPCDet for evaluation."
        ref = "[23] OpenPCDet Team. 2020. OpenPCDet toolkit."

        def hit(pid, text, start):
            return dict(
                paper_id=pid,
                title=pid,
                page=2,
                text=text,
                start=0,
                match_start=start,
                match_end=start + 9,
            )

        return dict(
            complete=True,
            document_total=2,
            occurrence_total=3,
            matches=[
                hit("a", text, text.index(term)),
                hit("b", ref, ref.index(term)),
                hit("b", ref, ref.rindex(term)),
            ],
        )

    def citation_locations(self, paper_id, number, page):
        assert (paper_id, number, page) == ("b", "23", 2)
        return [(1, 20)]

    def read_passages(self, paper_id, page, start, length):
        self.calls.append(("read_passages", paper_id, page))
        return dict(
            text="We discuss methods [23, 7, 31] in the introduction.",
            page=page,
            paper_id=paper_id,
            complete=True,
        )


class Model:
    model_name = "fake"

    def complete(self, system, user):
        if "intent" in system:
            return json.dumps(dict(intent="fulltext", term="OpenPCDet"))
        return json.dumps(
            {
                "papers": [
                    {
                        "id": "P1",
                        "summary": "作者使用该工具构建模型。",
                        "evidence": "M1",
                        "quote": "Models were built using OpenPCDet",
                    },
                    {
                        "id": "P2",
                        "summary": "作者在引言中讨论相关方法。",
                        "evidence": "R1",
                        "quote": "We discuss methods [23, 7, 31]",
                    },
                    {
                        "id": "P3",
                        "summary": "伪造论文",
                        "evidence": "M1",
                        "quote": "Models were built using OpenPCDet",
                    },
                ]
            }
        )

    def chat_tools(self, messages, tools, *, deadline):
        return {
            "tool_calls": [
                {
                    "function": {
                        "name": "read_passages",
                        "arguments": json.dumps({"paper_id": "b", "page": 1}),
                    }
                }
            ]
        }


def answer(client, question="有多少篇论文提到了 OpenPCDet？请逐篇总结内容。"):
    svc = GroundedAnswerService(None, client)
    svc.corpus_tools = Corpus()
    result = svc.answer(question, AnswerMode.auto)
    return result, svc.corpus_tools.calls


def test_validated_summary_and_indirect_page():
    result, calls = answer(Model())
    assert "2 篇论文、3 处匹配" in result.answer
    assert "作者使用该工具构建模型" in result.answer and "作者在引言" in result.answer
    assert "伪造论文" not in result.answer
    assert ("read_passages", "b", 1) in calls
    assert result.tool_result["returned_matches"] == 3
    assert len(result.tool_result["matches"]) == 3
    assert result.tool_result["related"][0]["page"] == 1
    assert result.tool_result["summary_status"] == "complete"
    assert result.generation_attempts == 1
    assert "Models were built using" not in result.answer
    assert any(s.action == "read_passages" for s in result.agent_trace.steps)


def test_ambiguous_intent():
    result, _ = answer(Model(), "请统计 OpenPCDet 的文献分布")
    assert result.tool_result["term"] == "OpenPCDet"
    assert any(s.action == "classify_intent" for s in result.agent_trace.steps)


def test_reject_foreign_source_and_unknown_quote():
    def fake(system, user):
        return json.dumps(
            {
                "papers": [
                    {"id": "P1", "summary": "虚构信息", "evidence": "M1", "quote": "invented sentence"},
                    {
                        "id": "P2",
                        "summary": "串用论文",
                        "evidence": "M1",
                        "quote": "Models were built using OpenPCDet",
                    },
                ]
            }
        )

    result, _ = answer(SimpleNamespace(model_name="fake", complete=fake))
    assert "虚构信息" not in result.answer and "串用论文" not in result.answer
    assert result.tool_result["summary_status"] == "unavailable"
    assert result.tool_result["complete"]


def test_model_failure_keeps_results():
    def fail(*a, **k):
        raise TimeoutError("private detail")

    result, _ = answer(SimpleNamespace(model_name="fake", complete=fail, chat_tools=fail))
    assert result.tool_result["complete"] and len(result.tool_result["matches"]) == 3
    assert "private detail" not in result.model_dump_json()
    assert "2 篇论文、3 处匹配" in result.answer


def test_report_ui_history_and_export(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ui"))
    import managed

    payload = answer(Model())[0].model_dump(mode="json")
    md = managed.report_markdown(payload)
    assert md.count("#### M") == 3 and md.count("#### R") == 1
    assert "We discuss methods" in md

    def request(client, method, path, **kwargs):
        assert method == "GET"
        if path.endswith("/messages"):
            return [{"role": "assistant", "content": payload["answer"], "payload": payload, "id": "1"}]
        return []

    monkeypatch.setenv("SC_RAG_MANAGED", "true")
    monkeypatch.setattr(managed.Client, "request", request)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/app.py")
    app.query_params["session_id"] = "session"
    app.run()
    assert not app.exception
    assert len(app.table) == 0
    assert any("查看命中原文" in e.label for e in app.expander)
    assert len(app.get("download_button")) == 2
    assert len(app.text) == 4


def test_exploration_auto_calls_tools():
    class Planner(Model):
        def complete(self, system, user):
            return '{"intent":"explore"}'

        def chat_tools(self, messages, tools, *, deadline):
            if messages[-1]["role"] == "tool":
                return {"content": "done"}
            return {
                "tool_calls": [
                    {
                        "id": "a",
                        "function": {"name": "search_papers", "arguments": '{"query":"safety"}'},
                    }
                ]
            }

    svc = GroundedAnswerService(None, Planner())
    calls = []

    def execute(name, args):
        calls.append((name, args))
        return {"papers": []}

    svc.corpus_tools = SimpleNamespace(
        schemas=[{"function": {"name": "search_papers"}}], execute=execute
    )
    result = svc.answer("请逐篇分析哪些论文研究安全测试")
    assert calls == [("search_papers", {"query": "safety"})]
    assert not result.tool_result["complete"]


def test_repair_only_missing_rows():
    class Repair(Model):
        def __init__(self):
            self.requests = []

        def complete(self, system, user):
            packet = json.loads(user)["papers"]
            self.requests.append([p["id"] for p in packet])
            if len(self.requests) == 1:
                return '{"papers":[{"id":"P1","summary":"工具用于建模","evidence":"M1"}]}'
            assert packet[0]["bibliography"]["number"] == "23"
            return '{"papers":[{"id":"P2","summary":"引言引用了工具","evidence":"R1"}]}'

    model = Repair()
    result, calls = answer(model)
    assert model.requests == [["P1", "P2"], ["P2"]]
    assert result.tool_result["summary_status"] == "complete"
    assert calls.count("search_fulltext") == 1


def test_zero_matches_and_capped_scan_skip_synthesis():
    svc = GroundedAnswerService(None, Model())
    for capped in [True, False]:
        svc.corpus_tools = SimpleNamespace(
            search_fulltext=lambda *a, **k: {
                "complete": True,
                "matches": [],
                "document_total": 0,
                "occurrence_total": 0,
                "truncated": capped,
            }
        )
        result = svc.answer("哪些论文提到 OpenPCDet？")
        assert result.tool_result["complete"] is not capped
        assert not result.generation_attempts


@pytest.mark.parametrize("question", [
    "有多少篇论文提到了 OpenPCDet？",
    "请帮我统计 OpenPCDet 的全库出现次数、命中篇数和每篇论文的 PDF 页码。",
    "How many papers mention OpenPCDet?",
])
def test_count_skips_planning_and_summarization(question):
    result, calls = answer(Model(), question)
    assert calls == ["search_fulltext"]
    assert result.generation_attempts == 0
    assert result.tool_result["summary_status"] == "skipped"
    assert result.tool_result["complete"] and len(result.tool_result["matches"]) == 3
    assert "| b | 2 | 2 |" in result.answer
    assert result.agent_trace.plan == ["search_fulltext", "count_matches"]
