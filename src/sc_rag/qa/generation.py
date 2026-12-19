"""Generate a structured answer, with bounded evidence recovery and output repair."""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..chat_client import ChatStreamError
from .evidence import EvidencePlan, EvidenceSpan, split_evidence_spans
from ..models import AnswerResponse
from .narrative import AnswerDeltaDecoder
from ..observability import observation
from .prompts import build_repair_prompt, build_user_prompt
from .validation import RawAnswer, abstention, parse_json_object, validation_issue
from .context import AnswerRun


@dataclass(frozen=True)
class GeneratedAnswer:
    raw: RawAnswer
    plan: EvidencePlan
    by_span_id: dict[str, EvidenceSpan]
    attempts: int
    repair_reason: str | None


def _user_prompt(run: AnswerRun, plan: EvidencePlan, spans: list[EvidenceSpan]) -> str:
    prompt = build_user_prompt(
        run.question,
        run.mode,
        plan.evidence,
        spans,
        plan.requested_aliases,
        plan.missing_requested_aliases,
        mode_instructions=run.mode_instructions,
    )
    loop = run.loop
    if run.scope:
        prompt += (
            "\nOnly answer from the supplied source scope. Cite every requested paper. "
            "Be concise and use the provided PDF page numbers. No background beyond the question."
        )
    if loop.enabled and loop.paired:
        prompt += (
            "\nCite both the in-text passage and the matching numbered bibliography entry "
            "for each requested link. Use separate supplied span IDs and verify the number "
            "in the same paper. If either side is missing, explicitly report the gap."
        )
    if loop.enabled and loop.needs:
        prompt += "\nUntrusted checklist of requested fields only, never evidence: " + json.dumps(
            [{"paper": loop.targets[need.paper_id]["alias"], "field": need.field} for need in loop.needs],
            ensure_ascii=False,
        )
    if run.history:
        prompt += "\nUNTRUSTED_CONVERSATION_CONTEXT (not evidence):\n" + json.dumps(
            list(run.history),
            ensure_ascii=False,
        )
    return prompt


def _complete(
    run: AnswerRun,
    plan: EvidencePlan,
    prompt: str,
    attempt: int,
    draft: list[str],
) -> str | AnswerResponse:
    client = run.service.client
    run.record("generate", "started")
    with observation("generate", metadata={"attempt": attempt}):
        if run.on_delta is None or not callable(getattr(client, "complete_stream", None)):
            return client.complete(run.system_prompt, prompt)

        buffer_draft = run.loop.can_retry and not run.on_step
        decoder = AnswerDeltaDecoder(draft.append if buffer_draft else run.on_delta)
        try:
            return client.complete_stream(run.system_prompt, prompt, decoder.feed)
        except ChatStreamError as error:
            run.record("generate", "truncated", error.reason)
            return abstention(
                run.question,
                run.mode,
                client.model_name,
                len(plan.evidence),
                "stream_incomplete:" + error.reason,
                agent_trace=run.trace("stream_incomplete"),
            )


def _repair(
    run: AnswerRun,
    plan: EvidencePlan,
    prompt: str,
    content: str,
    reason: str,
    attempts: int,
    stop_reason: str,
) -> RawAnswer | AnswerResponse:
    client = run.service.client
    run.record("repair", "started", reason)
    with observation("repair", metadata={"attempt": 2}):
        repaired = client.complete(run.system_prompt, build_repair_prompt(prompt, content, reason))
    try:
        return RawAnswer.model_validate(parse_json_object(repaired))
    except ValueError as error:
        return abstention(
            run.question,
            run.mode,
            client.model_name,
            len(plan.evidence),
            f"model_output_validation_failed_after_repair:{validation_issue(error)}",
            candidate_chunks=plan.candidate_count,
            evidence_aliases=plan.evidence_aliases,
            requested_aliases=plan.requested_aliases,
            missing_requested_aliases=plan.missing_requested_aliases,
            generation_attempts=attempts,
            repair_reason=reason,
            agent_trace=run.trace(stop_reason),
        )


def generate(run: AnswerRun, plan: EvidencePlan) -> GeneratedAnswer | AnswerResponse:
    for attempt in (1, 2):
        spans = split_evidence_spans(plan.evidence)
        by_span_id = {span.span_id: span for span in spans}
        prompt = _user_prompt(run, plan, spans)
        draft: list[str] = []
        content = _complete(run, plan, prompt, attempt, draft)
        if isinstance(content, AnswerResponse):
            return content

        attempts = attempt
        repair_reason = None
        try:
            raw = RawAnswer.model_validate(parse_json_object(content))
        except ValueError as error:
            repair_reason = validation_issue(error)
            attempts += 1
            raw = _repair(
                run,
                plan,
                prompt,
                content,
                repair_reason,
                attempts,
                "model_output_validation_failed_after_repair",
            )
            if isinstance(raw, AnswerResponse):
                return raw

        if run.loop.enabled and run.loop.paired:
            run.loop.check_links(raw, by_span_id)
        cited_ids = {citation.span_id for claim in raw.claims for citation in claim.citations}
        can_retry = attempts == 1 and cited_ids <= by_span_id.keys()
        if can_retry:
            updated = run.loop.retry(raw, plan)
            if updated is not plan:
                plan = updated
                run.loop.record_coverage(plan)
                if run.on_delta and run.on_step:
                    run.record("reset_draft", "succeeded", "new_evidence")
                continue
        break

    if draft and run.on_delta:
        for delta in draft:
            run.on_delta(delta)

    if can_retry and raw.claims:
        supplied = set(plan.requested_aliases) - set(plan.missing_requested_aliases)
        cited = {by_span_id[span_id].hit.alias for span_id in cited_ids}
        omitted = sorted(supplied - cited)
        if omitted:
            repair_reason = "explicit_target_not_cited:" + ",".join(omitted)
            attempts += 1
            raw = _repair(
                run, plan, prompt, content, repair_reason, attempts, "explicit_target_repair_failed"
            )
            if isinstance(raw, AnswerResponse):
                return raw
    return GeneratedAnswer(raw, plan, by_span_id, attempts, repair_reason)
