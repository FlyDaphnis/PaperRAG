"""Request-local state shared by the grounded answer stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Sequence

from ..agent.grounding import EvidenceLoop
from ..models import AgentStep, AgentTrace, AnswerMode
from ..observability import observation, update_current
from .prompts import MODE_INSTRUCTIONS, SYSTEM_PROMPT, infer_mode

if TYPE_CHECKING:
    from ..answering import GroundedAnswerService
    from .source_scope import Scope


def _classify(question: str, mode: AnswerMode, scope: Scope | None) -> AnswerMode:
    with observation("classify", input={"question": question}) as classification:
        resolved = infer_mode(question) if mode == AnswerMode.auto else mode
        if scope and mode in (AnswerMode.auto, AnswerMode.deep_search):
            resolved = AnswerMode.comparison if len(scope.papers) > 1 else AnswerMode.paper_lookup
        classification.update(metadata={"mode": resolved.value})
        return resolved


def _prompts(snapshot: dict | None) -> tuple[str, dict[AnswerMode, str]]:
    instructions = dict(MODE_INSTRUCTIONS)
    if not snapshot:
        return SYSTEM_PROMPT, instructions

    from ..prompt_settings import compose_answer_prompt

    config = snapshot["config"]
    system_prompt = compose_answer_prompt(config)
    for name in ("fundamentals", "paper_lookup", "comparison"):
        instructions[AnswerMode(name)] = config[name]
    update_current(metadata={"prompt_version": snapshot["version"]})
    return system_prompt, instructions


class AnswerRun:
    def __init__(
        self,
        service: GroundedAnswerService,
        question: str,
        mode: AnswerMode,
        *,
        scope: Scope | None,
        history: Sequence,
        steps: list[AgentStep],
        on_step: Callable[[AgentStep], None] | None,
        on_delta: Callable[[str], None] | None,
    ) -> None:
        self.service = service
        self.question = question
        self.scope = scope
        self.history = history
        self.steps = steps
        self.on_step = on_step
        self.on_delta = on_delta
        self.system_prompt, self.mode_instructions = _prompts(service.prompt_snapshot)
        self.mode = _classify(question, mode, scope)
        self.record("classify", "succeeded", f"mode={self.mode.value}")
        self.record("plan", "succeeded", "retrieve → validate → generate → gate")
        self.loop = EvidenceLoop(service, question, scope, self.mode, self.record_step)

    def record(self, action: str, status: str, detail: str = "") -> None:
        self.record_step(AgentStep(action=action, status=status, detail=detail))

    def record_step(self, step: AgentStep) -> None:
        self.steps.append(step)
        update_current(metadata={"last_action": step.action, "last_status": step.status})
        if self.on_step is not None:
            self.on_step(step)

    def trace(self, stop_reason: str = "") -> AgentTrace:
        plan = ["classify_question", "retrieve_evidence", "validate_grounding", "generate_or_abstain"]
        if self.loop.enabled:
            plan[2:2] = ["assess_evidence", "recover_missing_facts"]
        retrieved = any(step.action == "retrieve" for step in self.steps)
        return AgentTrace(
            task_type=self.mode,
            plan=plan,
            steps=list(self.steps),
            retrieval_rounds=self.loop.rounds if retrieved else 0,
            stop_reason=stop_reason,
        )
