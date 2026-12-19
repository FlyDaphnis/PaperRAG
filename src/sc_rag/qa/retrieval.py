"""Collect scoped or ranked candidates and check evidence coverage before generation."""

from __future__ import annotations

from .evidence import EvidencePlan, extract_requested_aliases, plan_evidence
from ..retrieval.hybrid import HybridRetriever
from ..models import AnswerMode, AnswerResponse, SearchHit
from .narrative import reference_question
from ..retrieval.bm25 import BM25Index
from .source_scope import Scope, scoped_hits
from .validation import abstention
from .context import AnswerRun


def _read_region(run: AnswerRun, scope: Scope) -> list[SearchHit] | AnswerResponse:
    hits = scoped_hits(scope, run.service.corpus_tools)
    pages = [(hit.alias, hit.page) for hit in hits]
    run.record("read_passages", "succeeded" if hits else "blocked", f"pdf_pages={pages}")
    if hits:
        return hits

    reason = scope.error or "source_region_not_found"
    response = abstention(
        run.question,
        run.mode,
        run.service.client.model_name,
        0,
        reason,
        generation_attempts=0,
        agent_trace=run.trace(reason),
    )
    if scope.error in ("unresolved_source", "ambiguous_source"):
        response.answer = "未能唯一定位指定论文，请提供论文全名或文件名。"
    else:
        response.answer = "无法可靠定位指定的 PDF 页或章节，请核对页码、表号或章节标题。"
    return response


def _initial_hits(run: AnswerRun) -> list[SearchHit] | AnswerResponse:
    scope = run.scope
    query = reference_question(run.question, run.history)
    if scope:
        detail = f"papers={len(scope.papers)};section={scope.section} {scope.number};pages={scope.pages}"
        run.record("resolve_source", "blocked" if scope.error else "succeeded", scope.error or detail)
        if scope.restricted:
            return _read_region(run, scope)

    retriever = run.service.retriever
    filters = {}
    if scope and isinstance(retriever, (HybridRetriever, BM25Index)):
        filters["paper_ids"] = frozenset(scope.ids)
    hits = retriever.search(query, run.service.retrieval_k, **filters).hits
    return [hit for hit in hits if not scope or hit.paper_id in scope.ids]


def _supplement(run: AnswerRun, candidates: list[SearchHit], requested: list[str]) -> None:
    scope = run.scope
    if scope and scope.restricted:
        return

    seen = {hit.chunk_id for hit in candidates}
    available = {hit.alias for hit in candidates}
    retriever = run.service.retriever
    search_alias = getattr(retriever, "search_alias", None)
    if search_alias is not None:
        for alias in requested:
            if alias in available:
                continue
            targeted = search_alias(run.question, alias, 1)
            for hit in targeted.hits:
                if hit.chunk_id not in seen and (not scope or hit.paper_id in scope.ids):
                    candidates.append(hit)
                    seen.add(hit.chunk_id)
            available.update(hit.alias for hit in targeted.hits)
            run.record("supplement_retrieve", "succeeded", f"alias={alias};hits={len(targeted.hits)}")

    if not scope and run.mode == AnswerMode.comparison and len(candidates) < 2:
        query = f"{run.question} method results limitations"
        run.record("query_rewrite", "started", query)
        initial_count = len(candidates)
        for hit in retriever.search(query, run.service.retrieval_k).hits:
            if hit.chunk_id not in seen:
                candidates.append(hit)
                seen.add(hit.chunk_id)
        run.record("supplement_retrieve", "succeeded", f"rewritten_hits={len(candidates) - initial_count}")


def _check_coverage(
    run: AnswerRun, plan: EvidencePlan, candidate_count: int
) -> EvidencePlan | AnswerResponse:
    scope = run.scope
    model = run.service.client.model_name
    evidence = plan.evidence
    parents = [item for item in evidence if item.hit.matched_child_ids]
    if parents:
        run.record(
            "expand_parent_context",
            "succeeded",
            f"parents={len(parents)};chars={sum(len(item.text) for item in parents)}",
        )
    run.record(
        "evidence_gate",
        "succeeded" if evidence else "blocked",
        f"chunks={len(evidence)};missing_aliases={','.join(plan.missing_requested_aliases)}",
    )
    if (
        scope
        and scope.restricted
        and (len(evidence) != candidate_count or any(item.text != item.hit.text.strip() for item in evidence))
    ):
        run.record("source_coverage", "blocked", "partial_context")
        response = abstention(
            run.question,
            run.mode,
            model,
            len(evidence),
            "incomplete_region",
            generation_attempts=0,
            agent_trace=run.trace("incomplete_region"),
        )
        response.answer = "指定范围未能完整放入证据上下文，请缩小页码范围或指定小节。"
        return response

    plan = run.loop.prepare(plan)
    if run.loop.enabled:
        run.loop.record_coverage(plan)
    if scope and plan.missing_requested_aliases:
        return abstention(
            run.question,
            run.mode,
            model,
            len(plan.evidence),
            "missing_scoped_evidence",
            requested_aliases=scope.aliases,
            missing_requested_aliases=plan.missing_requested_aliases,
            generation_attempts=0,
            agent_trace=run.trace("missing_scoped_evidence"),
        )
    if not plan.evidence:
        return abstention(
            run.question,
            run.mode,
            model,
            0,
            "retrieval_returned_no_evidence",
            candidate_chunks=plan.candidate_count,
            requested_aliases=plan.requested_aliases,
            missing_requested_aliases=plan.missing_requested_aliases,
            agent_trace=run.trace("retrieval_returned_no_evidence"),
        )
    return plan


def retrieve(run: AnswerRun) -> EvidencePlan | AnswerResponse:
    hits = _initial_hits(run)
    if isinstance(hits, AnswerResponse):
        return hits

    run.record("retrieve", "succeeded", f"initial_hits={len(hits)}")
    retriever = run.service.retriever
    restricted = run.scope and run.scope.restricted
    if not restricted and isinstance(retriever, HybridRetriever) and retriever.reranker and hits:
        run.record(
            "rerank",
            "succeeded",
            f"model={retriever.reranker.model_name};candidate_limit={retriever.rerank_k}",
        )
    known = run.service.known_aliases or list(dict.fromkeys(hit.alias for hit in hits))
    requested = run.scope.aliases if run.scope else extract_requested_aliases(run.question, known)
    candidates = list(hits)
    _supplement(run, candidates, requested)
    plan = plan_evidence(run.question, candidates, run.service.budget, known, requested_aliases=requested)
    return _check_coverage(run, plan, len(candidates))
