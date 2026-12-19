"""Exercise the public tool entry point with deterministic, offline plans."""

import json
import subprocess
import sys
from types import SimpleNamespace

from sc_rag import tool_agent
from sc_rag.answering import GroundedAnswerService
from sc_rag.models import AnswerMode


class ScriptedTools:
    schemas = [{"function": {"name": "search_papers"}}]

    def __init__(self):
        self.executed = []

    def execute(self, name, args):
        self.executed.append((name, args))
        return {}


def explore(monkeypatch, **limits):
    for key, value in limits.items():
        monkeypatch.setattr(tool_agent, key, value)
    tools = ScriptedTools()
    plans = []

    def plan(messages, schemas):
        plans.append(list(messages))
        calls = [
            {"id": str(index), "function": {"name": "search_papers", "arguments": args}}
            for index, args in enumerate(['{"query":"test","limit":1}', '{"limit":1,"query":"test"}'])
        ]
        return {"tool_calls": calls}

    service = GroundedAnswerService(None, SimpleNamespace(model_name="offline", chat_tools=plan))
    result = tool_agent.answer_with_tools(service, tools, "Investigate", AnswerMode.deep_search)
    return result, tools.executed, plans


def test_duplicate_arguments_are_not_executed_twice(monkeypatch):
    result, executed, plans = explore(monkeypatch)
    assert len(executed) == 1
    assert json.loads(plans[1][-1]["content"]) == {"error": "repeated_call"}
    assert result.tool_result["stop_reason"] == "no_new_evidence"
    assert result.tool_result["calls"] == 4


def test_call_limit_interrupts_a_multi_call_plan(monkeypatch):
    result, executed, plans = explore(monkeypatch, MAX_CALLS=1)
    assert len(executed) == len(plans) == 1
    assert result.tool_result["stop_reason"] == "call_budget"
    assert result.tool_result["calls"] == 1


def test_context_limit_prevents_the_first_model_call(monkeypatch):
    result, executed, plans = explore(monkeypatch, MAX_CONTEXT_CHARS=1)
    assert not plans and not executed
    assert result.tool_result["stop_reason"] == "context_budget"
    assert result.agent_trace.steps[0].detail == "context_budget;rounds=1;calls=0"


def test_round_limit_stops_before_second_plan(monkeypatch):
    result, executed, plans = explore(monkeypatch, MAX_ROUNDS=1)
    assert len(executed) == len(plans) == 1
    assert result.tool_result["stop_reason"] == "round_budget"
    assert result.agent_trace.retrieval_rounds == 1


def test_agent_imports_without_loading_the_answer_service():
    subprocess.run(
        [sys.executable, "-c", (
            "import sys; import sc_rag.tool_agent, sc_rag.grounding_loop; "
            "assert 'sc_rag.answering' not in sys.modules"
        )],
        check=True, timeout=10,
    )
