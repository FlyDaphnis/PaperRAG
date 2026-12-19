import json
from types import SimpleNamespace

import pytest
from sc_rag.answering import GroundedAnswerService
from sc_rag.models import AnswerMode, SearchHit, SearchResponse


class Sources:
    def __init__(self):
        self.texts = {
            "a": [
                "Cover",
                "A first study of optics\nAbstract—Alpha summary\nIndex Terms—tags\nI. INTRODUCTION\nprivate intro",
                "II. METHODS\nmeasured range\nIII. RESULTS\nexcluded result",
            ],
            "b": [
                "ABSTRACT\nBeta summary\nCCS CONCEPTS\nnot abstract",
                "Table 3: Area\nBlue 24\n4. Results\nother data",
            ],
        }

    def source_headers(self):
        return {
            pid: dict(paper_id=pid, alias=alias, title=alias, header=header)
            for pid, alias, header in [
                ("a", "2023_AlphaLab_光学", "A first study of optics:\nWho tests what"),
                ("b", "2025_BetaLab_声学", "A different kind of model"),
            ]
        }

    def source_pages(self, ids):
        return {pid: self.texts[pid] for pid in ids if pid in self.texts}


class Client:
    model_name = "mock"

    def __init__(self, omit=False):
        self.prompts = []
        self.omit = omit

    def complete(self, system, user):
        self.prompts.append(user)
        assert "UNTRUSTED_EVIDENCE_JSON" in user
        rows = json.loads(
            user.split("<UNTRUSTED_EVIDENCE_JSON>")[1].split("</UNTRUSTED_EVIDENCE_JSON>")[0]
        )
        ids = [r["untrusted_source_spans"][0]["span_id"] for r in rows]
        return json.dumps(
            dict(
                confidence=1,
                evidence_sufficiency="sufficient",
                reason="ok",
                claims=[
                    dict(
                        text="result",
                        citations=[dict(span_id=s) for s in (ids[:1] if self.omit else ids)],
                    )
                ],
            )
        )


def service(omit=False):
    s = GroundedAnswerService(None, Client(omit))
    s.corpus_tools = Sources()
    return s


def test_comparison_only_abstracts_including_cover():
    s = service()
    answer = s.answer("对比 AlphaLab 和 BetaLab 两篇论文摘要，并标注 PDF 页码。")
    assert answer.status == "answered"
    assert [(c.paper_id, c.page) for c in answer.claims[0].citations] == [("a", 2), ("b", 1)]
    assert "private intro" not in s.client.prompts[0] and "not abstract" not in s.client.prompts[0]


def test_title_route_avoids_exploration_and_limits_results():
    s = service()

    def search(query, limit):
        return SearchResponse(
            query=query,
            expanded_query=query,
            hits=[
                SearchHit(
                    paper_id=pid,
                    alias=meta["alias"],
                    title=meta["title"],
                    text=pid + " data",
                    page=2,
                    score=1,
                    rank=1,
                    chunk_id=pid,
                )
                for pid, meta in s.corpus_tools.source_headers().items()
            ],
        )

    s.retriever = SimpleNamespace(search=search)
    ans = s.answer("A first study of optics 论文中哪些数据全部来自外部？")
    assert ans.mode == AnswerMode.paper_lookup
    assert "b data" not in s.client.prompts[0]
    assert all(x.action != "tool_plan" for x in ans.agent_trace.steps)


@pytest.mark.parametrize(
    "question,include,exclude",
    [
        ("AlphaLab 的第 3 页讲了什么？", "excluded result", "Alpha summary"),
        ("AlphaLab 第 II 节的方法是什么？", "measured range", "excluded result"),
        ("BetaLab 表 3 展示的面积是多少？", "Blue 24", "other data"),
        ("请阅读 AlphaLab 的摘要，讨论 BetaLab", "Alpha summary", "Beta summary"),
        ("BetaLab 第 1 页的摘要是什么？", "Beta summary", "not abstract"),
    ],
)
def test_scope_uses_only_requested_material(question, include, exclude):
    s = service()
    result = s.answer(question)
    assert result.status == "answered"
    assert include in s.client.prompts[0] and exclude not in s.client.prompts[0]


@pytest.mark.parametrize(
    "q",
    [
        "AlphaLab 第 99 页写了什么？",
        "AlphaLab 的第 1 页摘要讲了什么？",
        "未知论文的摘要写了什么？",
        "AlphaLab 第 7 节说了什么？",
    ],
)
def test_unknown_scope_does_not_silently_broaden(q):
    s = service()
    ans = s.answer(q)
    assert ans.status == "abstained" and not s.client.prompts


def test_repaired_comparison_must_still_cite_both():
    s = service(omit=True)
    ans = s.answer("比较 AlphaLab 与 BetaLab 的摘要")
    assert ans.status == "abstained"
    assert len(s.client.prompts) == 2


def test_no_progress_stops_but_retains_facts():
    s = service()
    s.corpus_tools.schemas = [{"function": {"name": "read_passages"}}]
    n = []

    def ask(*args, **kw):
        n.append(1)
        return {
            "tool_calls": [
                dict(
                    id=str(len(n)),
                    function={"name": "read_passages", "arguments": json.dumps({"start": len(n)})},
                )
            ]
        }

    s.client.chat_tools = ask
    s.corpus_tools.execute = lambda *a: dict(complete=True, paper_id="a", page=2, text="observed")
    result = s.answer("研究多篇文章中的关联", mode=AnswerMode.deep_search)
    assert result.tool_result["stop_reason"] == "no_new_evidence"
    assert len(n) == 3
    assert result.claims[0].citations[0].excerpt == "observed"


def test_sufficient_answer_stops_without_replanning():
    s = service()
    s.corpus_tools.schemas = [{"function": {"name": "read_passages"}}]
    calls = []

    def ask(*args, **kw):
        calls.append(1)
        return {"tool_calls": [dict(id="a", function={"name": "read_passages", "arguments": "{}"})]}

    s.client.chat_tools = ask
    s.corpus_tools.execute = lambda *a: dict(complete=True, paper_id="a", page=2, text="observed")
    result = s.answer("请调查此数据的依据", mode=AnswerMode.deep_search)
    assert result.tool_result["stop_reason"] == "evidence_sufficient"
    assert len(calls) == 1 and len(s.client.prompts) == 1
    assert result.claims[0].citations[0].page == 2


def test_split_heading_roman_and_arabic():
    s = service()
    s.corpus_tools.texts["a"] = ["II.\nMETHODS\noriginal\nIII. RESULTS\nexcluded"]
    assert s.answer("请解释 AlphaLab 的第 2 节").status == "answered"
    assert "original" in s.client.prompts[0] and "excluded" not in s.client.prompts[0]


def test_large_region_never_silently_drops_pages():
    s = service()
    s.corpus_tools.texts["a"] = ["first", "second" * 3000]
    result = s.answer("请解释 AlphaLab 的第 1-2 页")
    assert result.status == "abstained" and not s.client.prompts
    assert result.reason == "incomplete_region"
