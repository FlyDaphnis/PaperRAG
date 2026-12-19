"""Validation helpers for grounded answering."""

from __future__ import annotations

import json
import re
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..models import AgentTrace, AnswerMode, AnswerResponse, AnswerStatus, EvidenceSufficiency
from ..observability import traced


class RawCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    span_id: str = Field(pattern=r"^E\d+\.S\d+$")


class RawClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    citations: list[RawCitation] = Field(min_length=1)


class RawAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str | None = None
    core_question_supported: bool | None = None

    evidence_sufficiency: EvidenceSufficiency
    confidence: float = Field(ge=0, le=1)
    claims: list[RawClaim]
    missing_information: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)


def validation_issue(error: json.JSONDecodeError | ValidationError | ValueError) -> str:
    if isinstance(error, ValidationError):
        details = [
            f"{'.'.join(str(part) for part in item['loc'])}:{item['type']}" for item in error.errors()[:4]
        ]
        return "schema:" + ",".join(details)
    if isinstance(error, json.JSONDecodeError):
        return f"json:{error.msg}@{error.pos}"
    return f"value:{error}"


def parse_json_object(content: str) -> dict[str, object]:
    value = content.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("Model output must be one JSON object")
    return parsed


@traced("finalize_abstention")
def abstention(
    question: str,
    mode: AnswerMode,
    model: str,
    retrieved_chunks: int,
    reason: str,
    sufficiency: EvidenceSufficiency = EvidenceSufficiency.insufficient,
    *,
    candidate_chunks: int = 0,
    evidence_aliases: Sequence[str] = (),
    requested_aliases: Sequence[str] = (),
    missing_requested_aliases: Sequence[str] = (),
    generation_attempts: int = 1,
    repair_reason: str | None = None,
    agent_trace: AgentTrace | None = None,
) -> AnswerResponse:
    return AnswerResponse(
        question=question,
        mode=mode,
        status=AnswerStatus.abstained,
        answer="现有语料证据不足，无法可靠回答该问题。",
        claims=[],
        evidence_sufficiency=sufficiency,
        confidence=0,
        reason=reason,
        missing_information=[],
        retrieved_chunks=retrieved_chunks,
        candidate_chunks=candidate_chunks,
        evidence_aliases=list(evidence_aliases),
        requested_aliases=list(requested_aliases),
        missing_requested_aliases=list(missing_requested_aliases),
        generation_attempts=generation_attempts,
        repair_reason=repair_reason,
        model=model,
        agent_trace=agent_trace,
    )
