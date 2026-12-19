"""Public entry point for bounded corpus exploration and exact full-text counts."""

import time

from .agent.executor import extract_hits as _hits, source_failed as _source_failed
from .agent.exploration import Exploration, PROTOCOL
from .agent.fulltext import answer_fulltext
from .agent.routing import extract_exhaustive_term, route_corpus_question
from .agent.state import ToolRun
from .models import AnswerResponse

MAX_ROUNDS = 6
MAX_CALLS = 12
EXPLORATION_SECONDS = 120
MAX_CONTEXT_CHARS = 60000


def answer_with_tools(
    service,
    corpus_tools,
    question,
    mode,
    on_step=None,
    on_delta=None,
    history=(),
    exhaustive_term=None,
    initial_steps=(),
) -> AnswerResponse:
    run = ToolRun(
        service=service,
        tools=corpus_tools,
        question=question,
        mode=mode,
        history=history,
        steps=list(initial_steps),
        on_step=on_step,
        on_delta=on_delta,
        deadline=time.monotonic() + EXPLORATION_SECONDS,
        max_calls=MAX_CALLS,
        max_rounds=MAX_ROUNDS,
        max_context_chars=MAX_CONTEXT_CHARS,
    )
    corpus_tools.deadline = run.deadline
    term = exhaustive_term or extract_exhaustive_term(question)
    if term:
        return answer_fulltext(run, term)
    return Exploration(run).answer()
