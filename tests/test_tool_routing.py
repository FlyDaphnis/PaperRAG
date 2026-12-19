from types import SimpleNamespace
from unittest.mock import patch
from sc_rag.answering import GroundedAnswerService
from sc_rag.models import AnswerMode


def test_exhaustive_question_routes_before_topk():
    service = GroundedAnswerService(SimpleNamespace(),SimpleNamespace())
    service.corpus_tools = object()
    with patch('sc_rag.tool_agent.extract_exhaustive_term',return_value='OpenPCDet'), patch('sc_rag.tool_agent.answer_with_tools',return_value='all') as call:
        assert service.answer('返回所有包含 OpenPCDet 的内容') == 'all'
        assert call.call_args.kwargs['exhaustive_term'] == 'OpenPCDet'


def test_deep_search_routes_to_tool_loop():
    service = GroundedAnswerService(SimpleNamespace(),SimpleNamespace())
    service.corpus_tools = object()
    with patch('sc_rag.tool_agent.extract_exhaustive_term',return_value=None), patch('sc_rag.tool_agent.answer_with_tools',return_value='deep') as call:
        assert service.answer('比较实际使用情况',AnswerMode.deep_search) == 'deep'
        assert call.call_args.args[3] == AnswerMode.deep_search
