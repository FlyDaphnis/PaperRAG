"""Synthetic sources only. No regression questions or model calls."""

import json
import re
from types import SimpleNamespace

from sc_rag.answering import GroundedAnswerService
from sc_rag.grounding_loop import EvidenceLoop
from sc_rag.evidence import plan_evidence
from sc_rag.models import AnswerMode, SearchResponse
from sc_rag.parent_child import build_document_chunks
from sc_rag.search import BM25Index
from sc_rag.source_scope import resolve_scope
from sc_rag.validation import RawAnswer


def raw(status="sufficient", ids=("E1.S1",), missing=()):
    return dict(
        answer="value " + "".join(f"[{i}]" for i in ids),
        evidence_sufficiency=status,
        claims=(
            [dict(text="value", citations=[dict(span_id=i) for i in ids])]
            if ids
            else []
        ),
        reason="reading",
        confidence=0.8,
        missing_information=list(missing),
    )


class FakeClient:
    model_name = "offline"

    def __init__(self):
        self.plans = []
        self.prompts = []
        self.tasks = []
        self.responses = []

    def complete(self, system, prompt):
        if "Decompose" in system:
            self.plans.append(json.loads(prompt))
            return json.dumps({"tasks": self.tasks})
        rows = json.loads(
            re.search(
                r"<UNTRUSTED_EVIDENCE_JSON>(.*)</UNTRUSTED_EVIDENCE_JSON>", prompt, re.S
            )[1]
        )
        self.prompts.append(rows)
        return json.dumps(
            self.responses.pop(0)
            if self.responses
            else raw(ids=[r["untrusted_source_spans"][0]["span_id"] for r in rows])
        )

    def complete_stream(self, system, prompt, feed):
        content = self.complete(system, prompt)
        feed(content)
        return content


def setup():
    pages = {
        "AlphaLab": [
            "1. Introduction\nShared preview for AlphaLab.",
            "2. Analysis\nAnalysis uses Flume [7].",
            "3. Discussion\nThe calibration coefficient equals 0.75.",
            "References\n[7] Doe. Flume. 2010.",
        ],
        "BetaLab": [
            "1. Introduction\nShared preview for BetaLab.",
            "2. Materials\nWe measured copper concentration.",
            "References\n[7] Wrong source. 1999.",
        ],
    }
    chunks = []
    parents = {}
    for pid, doc in pages.items():
        ps, cs = build_document_chunks(list(enumerate(doc, 1)), pid, pid, pid)
        parents.update({p.parent_id: p for p in ps})
        chunks.extend(cs)
    bm = BM25Index(chunks, parents=parents)

    def search(query, limit):
        return SearchResponse(
            query=query, expanded_query=query, hits=bm.search("Shared preview", 2).hits
        )

    service = GroundedAnswerService(
        SimpleNamespace(bm25=bm, search=search), FakeClient()
    )
    service.corpus_tools = SimpleNamespace(
        excluded=set(),
        source_pages=lambda ids: {pid: pages[pid] for pid in ids},
        source_headers=lambda: {
            pid: dict(paper_id=pid, alias=pid, title=pid, header=doc[0])
            for pid, doc in pages.items()
        },
    )
    return service, pages


def test_exact_dual_target_restricts_body_but_joins_the_correct_entry():
    svc, _ = setup()
    result = svc.answer("AlphaLab 第 2 页中 Flume 引用几号？核实正文和文末作者")
    text = str(svc.client.prompts)
    assert "Doe" in text and "Wrong source" not in text and "calibration" not in text
    assert result.status == "answered"
    assert {c.page for c in result.claims[0].citations} == {2, 4}
    assert any(step.action == "lookup_reference" for step in result.agent_trace.steps)


def test_link_requires_matching_body_and_bibliography():
    svc, _ = setup()
    svc.client.responses = [raw()]
    result = svc.answer("AlphaLab 第 2 页正文与文末条目对应吗？")
    assert result.status == "partial" and result.missing_information


def test_multiple_table_targets_stay_separate():
    svc, pages = setup()
    pages["AlphaLab"] = ["Table 1: Fruits\nA 12\nTable 2: WrongA\nB 74"]
    pages["BetaLab"] = ["Table 1: WrongB\nA 72\nTable 2: Notes\nZ 11"]
    result = svc.answer("比较 AlphaLab 表 1 和 BetaLab 表 2")
    text = str(svc.client.prompts)
    assert result.status == "answered" and "Fruits" in text and "Notes" in text
    assert "Wrong" not in text
    assert not svc.client.plans


def test_explicit_boundary_forbids_recovery():
    svc, _ = setup()
    svc.client.responses = [raw("partial", missing=["missing"])]
    result = svc.answer("只看 AlphaLab 第 2 页，不查文末。正文说明什么？")
    assert result.status == "partial" and len(svc.client.prompts) == 1
    assert "Doe" not in str(svc.client.prompts)
    assert not any(s.action == "targeted_search" for s in result.agent_trace.steps)


def test_coverage_rejects_wrong_paper_span_and_recovers_missing_material():
    svc, _ = setup()
    svc.client.tasks = [
        dict(source="P1", fact="preview", query="preview", spans=["E1.S1"]),
        dict(source="P2", fact="metal", query="copper concentration", spans=["E1.S1"]),
    ]
    ans = svc.answer("比较 AlphaLab 与 BetaLab 的材料")
    assert ans.status == "answered"
    assert "copper" in str(svc.client.prompts) and "Wrong source" not in str(
        svc.client.prompts
    )
    steps = ans.agent_trace.steps
    assert any(
        s.action == "evidence_evaluate" and "missing=1" in s.detail for s in steps
    )
    assert any(s.action == "targeted_search" and "BetaLab" in s.detail for s in steps)
    assert ans.agent_trace.retrieval_rounds == 2


def test_retry_uses_missing_information_and_only_final_draft_survives():
    svc, _ = setup()
    svc.client.responses = [raw("partial", missing=["calibration coefficient"])]
    deltas = []
    result = svc.answer("AlphaLab 论文的参数", on_delta=deltas.append)
    assert len(svc.client.prompts) == 2
    assert "calibration" not in str(svc.client.prompts[0])
    assert "calibration" in str(svc.client.prompts[1])
    assert "Shared preview" in str(svc.client.prompts[1])
    assert "BetaLab" not in str(svc.client.prompts)
    assert "".join(deltas).count("value") == 1
    assert result.generation_attempts == 2 and result.status == "answered"


def test_budget_and_stall_leave_original_unchanged():
    svc, _ = setup()
    q = "AlphaLab 论文测量"
    scope = resolve_scope(q, svc.corpus_tools)
    loop = EvidenceLoop(svc, q, scope, AnswerMode.paper_lookup, lambda step: None)
    plan = plan_evidence(q, svc.retriever.search(q, 2).hits[:1], svc.budget, [])
    res = RawAnswer.model_validate(raw("partial", missing=["calibration"]))
    loop.calls = 8
    assert loop.retry(res, plan) is plan
    loop.calls = 0
    loop.deadline = 0
    assert loop.retry(res, plan) is plan


def test_no_external_fallback_for_unknown_second_table():
    svc, _ = setup()
    result = svc.answer("比较 AlphaLab 表 1 和 UnknownStudy 表 2")
    assert result.status == "abstained" and not svc.client.prompts


def test_sse_replay_reset_once_between_generations(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ui"))
    from managed import apply_event

    svc, _ = setup()
    svc.client.responses = [raw("partial", missing=["coefficient"])]
    events = []
    svc.answer(
        "AlphaLab 论文的参数",
        on_delta=lambda delta: events.append(("delta", dict(text=delta))),
        on_step=lambda step: events.append(("step", step.model_dump())),
    )
    state = {}
    assert sum(e.get("action") == "reset_draft" for _, e in events) == 1
    for sequence, (kind, data) in enumerate(events, 1):
        assert apply_event(state, sequence, kind, data)
        assert not apply_event(state, sequence, kind, data)
    assert state["draft"].count("value") == 1


def test_sufficient_assessment_avoids_lookup():
    svc, _ = setup()
    svc.client.tasks = [
        dict(source="P1", fact="topic", query="topic", spans=["E1.S1"]),
        dict(source="P2", fact="topic", query="topic", spans=["E2.S1"]),
    ]
    result = svc.answer("比较 AlphaLab 和 BetaLab 的主题")
    assert result.generation_attempts == 1 and result.agent_trace.retrieval_rounds == 1
    assert all(
        s.action not in ("targeted_search", "expand_neighbors")
        for s in result.agent_trace.steps
    )


def test_no_novel_evidence_no_second_generation():
    svc, _ = setup()
    bm = svc.retriever.bm25
    bm.parents = {k: v for k, v in bm.parents.items() if v.page == 1}
    svc.client.responses = [raw("partial", missing=["unknown"])]
    result = svc.answer("AlphaLab 论文的主题")
    assert result.status == "partial" and result.generation_attempts == 1
    assert any(s.detail == "no_new_evidence" for s in result.agent_trace.steps)


def test_local_expansion_is_in_document_and_not_bibliography():
    svc, _ = setup()
    q = "AlphaLab 论文介绍"
    scope = resolve_scope(q, svc.corpus_tools)
    loop = EvidenceLoop(svc, q, scope, AnswerMode.paper_lookup, lambda s: None)
    loop._load()
    p = next(p for p in loop.origins["AlphaLab"] if p.page == 3)
    from sc_rag.grounding_loop import _window

    neighbors = loop._adjacent([_window(p)])
    assert [(h.paper_id, h.page) for h in neighbors] == [("AlphaLab", 2)]
    assert not loop._adjacent([_window(p)])


def test_bibliography_hit_can_find_in_text_marker_even_when_only_entry_was_ranked():
    svc, _ = setup()
    bm = svc.retriever.bm25
    svc.retriever.search = lambda query, limit: bm.search("Doe", 1)
    answer = svc.answer("AlphaLab 正文 [7] 对应文末书目是什么？")
    assert {c.page for claim in answer.claims for c in claim.citations} >= {2, 4}
    assert "Wrong source" not in str(svc.client.prompts)
