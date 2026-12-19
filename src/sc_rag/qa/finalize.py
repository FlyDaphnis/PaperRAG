"""Enforce the evidence contract, bind citations and render the final response."""

from __future__ import annotations

import re

from .evidence import EvidenceSpan
from ..models import AnswerClaim, AnswerMode, AnswerResponse, AnswerStatus, Citation, EvidenceSufficiency
from .narrative import is_single_definition, narrative_issue, render_references
from ..observability import observation
from .validation import abstention
from .context import AnswerRun
from .generation import GeneratedAnswer


def _reject(
    run: AnswerRun,
    generated: GeneratedAnswer,
    reason: str,
    sufficiency: EvidenceSufficiency = EvidenceSufficiency.insufficient,
    *,
    stop_reason: str = "",
) -> AnswerResponse:
    plan = generated.plan
    return abstention(
        run.question,
        run.mode,
        run.service.client.model_name,
        len(plan.evidence),
        reason,
        sufficiency,
        candidate_chunks=plan.candidate_count,
        evidence_aliases=plan.evidence_aliases,
        requested_aliases=plan.requested_aliases,
        missing_requested_aliases=plan.missing_requested_aliases,
        generation_attempts=generated.attempts,
        repair_reason=generated.repair_reason,
        agent_trace=run.trace(stop_reason),
    )


def _check_support(run: AnswerRun, generated: GeneratedAnswer) -> AnswerResponse | None:
    raw = generated.raw
    partial = raw.evidence_sufficiency == EvidenceSufficiency.partial
    ambiguous_definition = (
        is_single_definition(run.question) and partial and raw.core_question_supported is not True
    )
    if raw.core_question_supported is False or ambiguous_definition:
        reason = "core_question_not_supported"
        run.record("relevance_gate", "blocked", reason)
        response = _reject(run, generated, reason, stop_reason=reason)
        response.answer = (
            "指定原文没有提供足够证据，无法确认所问内容。"
            if run.scope
            else "当前检索到的论文证据不足以直接回答这个问题。相关概念的说明不能替代所问概念的定义。"
        )
        response.missing_information = raw.missing_information
        return response

    if raw.evidence_sufficiency == EvidenceSufficiency.insufficient:
        if raw.claims:
            return _reject(run, generated, "insufficient_output_contained_claims")
        response = _reject(run, generated, raw.reason)
        response.confidence = raw.confidence
        response.missing_information = raw.missing_information
        return response

    if partial and not raw.missing_information:
        return _reject(run, generated, "partial_output_contained_no_missing_information")
    if partial and run.mode == AnswerMode.comparison:
        cited_aliases = {
            generated.by_span_id[citation.span_id].hit.alias
            for claim in raw.claims
            for citation in claim.citations
            if citation.span_id in generated.by_span_id
        }
        if len(cited_aliases) < 2:
            return _reject(run, generated, "comparison_partial_missing_source_coverage")
    if raw.evidence_sufficiency == EvidenceSufficiency.sufficient and raw.missing_information:
        return _reject(run, generated, "sufficient_output_contained_missing_information")
    if not raw.claims:
        return _reject(run, generated, "supported_output_contained_no_claims", raw.evidence_sufficiency)
    return None


def _citation(span: EvidenceSpan) -> Citation:
    return Citation(
        evidence_id=span.evidence_id,
        span_id=span.span_id,
        chunk_id=span.hit.chunk_id,
        paper_id=span.hit.paper_id,
        alias=span.hit.alias,
        title=span.hit.title,
        page=span.hit.page,
        excerpt=span.text,
        matched_child_ids=span.hit.matched_child_ids,
    )


def _bind_claims(run: AnswerRun, generated: GeneratedAnswer) -> list[AnswerClaim] | AnswerResponse:
    unique: dict[str, AnswerClaim] = {}
    for claim in generated.raw.claims:
        span_ids = dict.fromkeys(citation.span_id for citation in claim.citations)
        if not span_ids.keys() <= generated.by_span_id.keys():
            return _reject(run, generated, "claim_referenced_unknown_span")
        citations = [_citation(generated.by_span_id[span_id]) for span_id in span_ids]
        key = " ".join(claim.text.casefold().split())
        if key not in unique:
            unique[key] = AnswerClaim(text=claim.text, citations=citations)
        else:
            existing = unique[key]
            seen = {citation.span_id for citation in existing.citations}
            existing.citations.extend(citation for citation in citations if citation.span_id not in seen)

    claims = list(unique.values())
    if run.scope:
        cited = {citation.paper_id for claim in claims for citation in claim.citations}
        if not set(run.scope.ids) <= cited:
            return _reject(run, generated, "incomplete_source_coverage")
    return claims


def _narrative_issue(run: AnswerRun, generated: GeneratedAnswer, answer: str) -> str | None:
    issue = narrative_issue(answer, generated.raw.claims)
    if issue is not None:
        return issue
    ids = re.findall(r"\[(E\d+\.S\d+)\]", answer)
    spans = [generated.by_span_id[span_id] for span_id in ids]
    if run.loop.enabled and run.loop.paired and not run.loop.links_present(spans):
        return "narrative_missing_reference_pair"
    if run.scope and not set(run.scope.ids) <= {span.hit.paper_id for span in spans}:
        return "narrative_missing_target_paper"
    return None


def _render(run: AnswerRun, generated: GeneratedAnswer, claims: list[AnswerClaim]) -> str:
    raw = generated.raw
    missing = "未找到充分证据：" + "；".join(raw.missing_information) if raw.missing_information else ""
    if raw.answer is not None:
        issue = _narrative_issue(run, generated, raw.answer)
        if issue is None:
            citations = {citation.span_id: citation for claim in claims for citation in claim.citations}
            text = render_references(raw.answer, citations)
            return text + "\n\n" + missing if missing else text
        run.record("narrative_validate", "fallback", issue)

    lines = []
    for claim in claims:
        labels = dict.fromkeys(f"[{citation.alias}, PDF p.{citation.page}]" for citation in claim.citations)
        lines.append(f"{claim.text} {' '.join(labels)}")
    if missing:
        lines.append(missing)
    return "\n".join(lines)


def finalize(run: AnswerRun, generated: GeneratedAnswer) -> AnswerResponse:
    with observation("validate", kind="guardrail"):
        run.record("validate", "started", "checking citation contract")
        rejection = _check_support(run, generated)
        if rejection is not None:
            return rejection
        claims = _bind_claims(run, generated)
        if isinstance(claims, AnswerResponse):
            return claims

        text = _render(run, generated, claims)
        raw = generated.raw
        plan = generated.plan
        partial = raw.evidence_sufficiency == EvidenceSufficiency.partial
        status = AnswerStatus.partial if partial else AnswerStatus.answered
        run.record("validate", "succeeded", "citation contract checked")
        run.record("finalize", "succeeded", status.value)
        with observation("finalize", metadata={"status": status.value}):
            return AnswerResponse(
                question=run.question,
                mode=run.mode,
                status=status,
                answer=text,
                claims=claims,
                evidence_sufficiency=raw.evidence_sufficiency,
                confidence=raw.confidence,
                reason=raw.reason,
                missing_information=raw.missing_information,
                retrieved_chunks=len(plan.evidence),
                candidate_chunks=plan.candidate_count,
                evidence_aliases=plan.evidence_aliases,
                requested_aliases=plan.requested_aliases,
                missing_requested_aliases=plan.missing_requested_aliases,
                generation_attempts=generated.attempts,
                repair_reason=generated.repair_reason,
                model=run.service.client.model_name,
                agent_trace=run.trace("answer_completed"),
            )
