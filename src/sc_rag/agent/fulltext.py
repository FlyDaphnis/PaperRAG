"""Paginate literal matches independently of ranked search and model planning."""

from dataclasses import dataclass, field
import time

from ..tools.report import build_report, counts_only
from ..models import AgentTrace, AnswerClaim, AnswerResponse, Citation, SearchHit
from .executor import extract_hits, source_failed
from .state import ToolRun


@dataclass
class Scan:
    result: dict = field(default_factory=dict)
    matches: list[dict] = field(default_factory=list)
    hits: dict[str, SearchHit] = field(default_factory=dict)
    calls: int = 0
    coverage_failed: bool = False
    pagination_complete: bool = False
    reason: str = "call_budget"

    @property
    def coverage_complete(self) -> bool:
        return self.result.get("complete") is True and not self.coverage_failed

    @property
    def paper_count(self) -> int:
        return self.result.get("document_total", len({hit.paper_id for hit in self.hits.values()}))

    @property
    def occurrence_count(self) -> int:
        return self.result.get("occurrence_total", len(self.matches))

    def collect(self, result: dict) -> int:
        self.result = result if isinstance(result, dict) else {}
        if not isinstance(result, dict) or result.get("error"):
            raise ValueError()
        self.coverage_failed |= bool(
            result.get("errors") or result.get("incomplete") or result.get("complete") is not True
        )
        batch = result.get("matches", [])
        valid = [
            row
            for row in batch
            if isinstance(row, dict)
            and row.get("paper_id")
            and row.get("page")
            and row.get("text")
            and not source_failed(result, row)
        ]
        self.coverage_failed |= len(valid) != len(batch)
        self.matches.extend(valid)
        for hit in extract_hits(result):
            self.hits[hit.chunk_id] = hit
        return len(batch)

    def check_counts(self) -> None:
        distinct = len({row["paper_id"] for row in self.matches})
        if len(self.matches) != self.occurrence_count or distinct != self.paper_count:
            self.pagination_complete = False
            self.reason = "count_mismatch"
        else:
            self.reason = "scan_complete"


def _scan(run: ToolRun, term: str) -> Scan:
    scan = Scan()
    offset = 0
    for attempt in range(1, run.max_calls + 1):
        scan.calls = attempt
        if time.monotonic() >= run.deadline:
            scan.reason = "deadline"
            break
        try:
            run.step("search_fulltext", "started", f"offset={offset}")
            count = scan.collect(run.tools.search_fulltext(term, offset=offset, limit=50))
            run.step(
                "search_fulltext",
                "partial" if scan.coverage_failed else "succeeded",
                f"offset={offset};matches={count}",
            )
            next_offset = scan.result.get("next_offset")
            scan.pagination_complete = next_offset is None and not (
                scan.result.get("truncated") or scan.result.get("has_more")
            )
        except Exception:
            scan.coverage_failed = True
            scan.reason = "tool_failed"
            run.step("search_fulltext", "failed")
            break
        if scan.coverage_complete and scan.pagination_complete:
            scan.check_counts()
            break
        if not isinstance(next_offset, int) or next_offset <= offset:
            scan.reason = "coverage_unconfirmed"
            break
        offset = next_offset
    return scan


def _claims(scan: Scan) -> list[AnswerClaim]:
    claims = []
    for number, hit in enumerate(scan.hits.values(), 1):
        citation = Citation(
            evidence_id=f"E{number}",
            span_id=f"E{number}S1",
            chunk_id=hit.chunk_id,
            paper_id=hit.paper_id,
            alias=hit.alias,
            title=hit.title,
            page=hit.page,
            excerpt=hit.text,
        )
        claims.append(AnswerClaim(text=hit.text, citations=[citation]))
    return claims


def answer_fulltext(run: ToolRun, term: str) -> AnswerResponse:
    scan = _scan(run, term)
    complete = scan.reason == "scan_complete"
    qualifier = "共" if scan.coverage_complete and scan.reason != "count_mismatch" else "目前报告"
    answer = (
        f"{qualifier} {scan.paper_count} 篇论文、{scan.occurrence_count} 处匹配；"
        f"本次返回 {len(scan.matches)} 条匹配内容。"
    )
    answer += (
        "全文扫描及结果分页已完成。" if complete else "结果尚未完整返回或扫描覆盖不完整，不能视为全部内容。"
    )
    run.step(
        "count_matches",
        "succeeded" if complete else "partial",
        f"papers={scan.paper_count};occurrences={scan.occurrence_count};returned={len(scan.matches)}",
    )
    report, metadata, attempts = build_report(
        run.service,
        run.tools,
        run.question,
        term,
        scan.matches,
        run.step,
        run.deadline,
        remaining_calls=run.max_calls - scan.calls,
        complete=complete,
    )
    plan = ["search_fulltext", "count_matches"]
    if not counts_only(run.question) and scan.matches and complete:
        plan.extend(["inspect_sources", "summarize"])
    return AnswerResponse(
        question=run.question,
        mode=run.mode,
        status="answered" if complete else "partial",
        answer=answer + report,
        claims=_claims(scan),
        evidence_sufficiency="sufficient" if complete else "partial",
        confidence=1 if complete else 0,
        reason=scan.reason,
        retrieved_chunks=len(scan.hits),
        model=run.service.client.model_name,
        generation_attempts=attempts,
        agent_trace=AgentTrace(
            task_type=run.mode,
            steps=run.steps,
            stop_reason=scan.reason,
            plan=plan,
            retrieval_rounds=sum(
                step.action == "search_fulltext" and step.status == "started" for step in run.steps
            ),
        ),
        tool_result={
            **scan.result,
            **metadata,
            "term": term,
            "matches": scan.matches,
            "complete": complete,
            "incomplete": not complete,
            "extraction_complete": scan.coverage_complete,
            "coverage_status": "complete" if scan.coverage_complete else "partial",
            "pagination_complete": scan.pagination_complete,
            "returned_matches": len(scan.matches),
        },
    )
