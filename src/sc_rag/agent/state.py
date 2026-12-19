"""Per-request inputs, budgets and event stream for both tool routes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence

from ..models import AgentStep, AnswerMode

if TYPE_CHECKING:
    from ..answering import GroundedAnswerService
    from ..tools.corpus import CorpusTools


@dataclass
class ToolRun:
    service: GroundedAnswerService
    tools: CorpusTools
    question: str
    mode: AnswerMode
    history: Sequence
    steps: list[AgentStep]
    on_step: Callable[[AgentStep], None] | None
    on_delta: Callable[[str], None] | None
    deadline: float
    max_calls: int
    max_rounds: int
    max_context_chars: int

    def step(self, action: str, status: str, detail: str = "") -> None:
        item = AgentStep(action=action, status=status, detail=detail)
        self.steps.append(item)
        if self.on_step:
            self.on_step(item)
