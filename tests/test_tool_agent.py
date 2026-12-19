from types import SimpleNamespace
import pytest
from sc_rag.tool_agent import answer_with_tools, extract_exhaustive_term
from sc_rag.answering import GroundedAnswerService
from sc_rag.models import AnswerMode

class Tools:
    schemas = [{'type': 'function', 'function': {'name': 'search_fulltext', 'parameters': {'type': 'object'}}}]
    def __init__(self): self.calls = 0
    def search_fulltext(self, term, **kwargs):
        self.calls += 1
        return {'matches': [{'paper_id': 'paper-1', 'page': 1, 'text': 'OpenPCDet example'}], 'complete': True}
    def execute(self, name, args):
        self.calls += 1
        return {}

class Client:
    model_name = 'fake'
    def __init__(self, args='{}'): self.args = args; self.calls = 0
    def chat_tools(self, messages, tools, *, deadline):
        self.calls += 1
        return {'role': 'assistant', 'tool_calls': [{'id': str(self.calls), 'function': {'name': 'search_fulltext', 'arguments': self.args}}]}

def service(client): return GroundedAnswerService(None, client)

def test_exhaustive_no_model():
    tools = Tools()
    result = answer_with_tools(service(SimpleNamespace(model_name='unused')), tools, '所有包含 openpcdet 的内容', AnswerMode.auto)
    assert extract_exhaustive_term('所有包含 openpcdet 的内容') == 'openpcdet'
    assert result.tool_result['complete']
    assert result.claims[0].citations[0].paper_id == 'paper-1'
    assert tools.calls == 1

@pytest.mark.parametrize('args,executed', [('{}', 1), ('{broken', 0), ('[]', 0)])
def test_bounded_repeated_and_malformed(args, executed):
    client, tools = Client(args), Tools()
    result = answer_with_tools(service(client), tools, 'Investigate', AnswerMode.deep_search)
    assert client.calls == 2
    assert result.tool_result['stop_reason'] == 'no_new_evidence'
    assert tools.calls == executed
    assert result.status == 'abstained'
    assert not result.tool_result['complete']

def test_failure_not_complete():
    tools = Tools()
    def fail(*args, **kwargs): raise RuntimeError('private detail')
    tools.search_fulltext = fail
    result = answer_with_tools(service(SimpleNamespace(model_name='unused')), tools, '所有包含 x 的内容', AnswerMode.auto)
    assert not result.tool_result['complete']
    assert 'private detail' not in result.model_dump_json()

def test_pagination():
    tools = Tools()
    def scan(term, offset, limit):
        return {'matches': [], 'complete': True, 'next_offset': None if offset else 50}
    tools.search_fulltext = scan
    result = answer_with_tools(service(SimpleNamespace(model_name='unused')), tools, '所有包含 x 的内容', AnswerMode.auto)
    assert result.tool_result['complete']


@pytest.mark.parametrize('question,term', [
    ('请帮我返回所有包含 openpcdet 的内容并给出来源论文。', 'openpcdet'),
    ('所有包含“OpenPCDet”的内容，请列出来源。', 'OpenPCDet'),
    ('全部提到 OpenPCDet 的段落？', 'OpenPCDet'),
    ('Show all mentions of OpenPCDet and cite sources.', 'OpenPCDet'),
    ('All occurrences of OpenPCDet?', 'OpenPCDet'),
    ('What is OpenPCDet?', None),
])
def test_extraction_wording(question, term):
    assert extract_exhaustive_term(question) == term


def test_exact_request_scan_term_and_counts():
    tools = Tools()
    original = tools.search_fulltext
    def scan(term, **kwargs):
        assert term == 'openpcdet'
        return {**original(term, **kwargs), 'document_total': 9, 'occurrence_total': 40}
    tools.search_fulltext = scan
    result = answer_with_tools(service(SimpleNamespace(model_name='unused')), tools,
        '请帮我返回所有包含 openpcdet 的内容并给出来源论文。', AnswerMode.auto)
    assert '9 篇论文、40 处匹配' in result.answer
    assert '本次返回 1 条' in result.answer
    assert 'PDF p.1' in result.answer


def test_unknown_tool_never_executes():
    client, tools = Client(), Tools()
    original = client.chat_tools
    def plan(*args, **kwargs):
        message = original(*args, **kwargs)
        message['tool_calls'][0]['function']['name'] = 'shell'
        return message
    client.chat_tools = plan
    result = answer_with_tools(service(client), tools, 'Investigate', AnswerMode.deep_search)
    assert tools.calls == 0
    assert result.claims == []


def test_plural_errors_are_not_evidence():
    client, tools = Client(), Tools()
    tools.execute = lambda *args: {'errors': [{'code': 'failed'}], 'complete': False,
        'matches': [{'paper_id': 'paper-1', 'page': 1, 'text': 'Fabricated'}]}
    result = answer_with_tools(service(client), tools, 'Investigate', AnswerMode.deep_search)
    assert result.claims == []
    assert '探索未完整完成' in result.answer


def test_later_failure_invalidates_coverage():
    tools = Tools()
    def scan(term, offset, limit):
        if offset:
            raise RuntimeError('failure')
        return {'matches': [], 'complete': True, 'next_offset': 50}
    tools.search_fulltext = scan
    result = answer_with_tools(service(SimpleNamespace(model_name='unused')), tools,
        '所有包含 x 的内容', AnswerMode.auto)
    assert not result.tool_result['complete']
    assert result.tool_result['coverage_status'] == 'partial'


def test_ranked_paper_previews_are_evidence_but_metadata_is_not():
    from sc_rag.tool_agent import _hits
    result = {'papers': [
        {'paper_id': 'paper-1', 'alias': 'P1', 'title': 'Paper One', 'page': 2,
         'text': 'Real retrieved passage', 'score': 0.9},
        {'paper_id': 'paper-2', 'title': 'Metadata only'},
    ], 'retrieval_ranked': True}
    hits = list(_hits(result))
    assert len(hits) == 1
    assert hits[0].paper_id == 'paper-1'
    assert hits[0].text == 'Real retrieved passage'
    assert hits[0].page == 2


def test_partial_results_keep_unaffected_sources_and_pages():
    from sc_rag.tool_agent import _hits
    result = {'complete': False, 'errors': [
        {'paper_id': 'paper-1', 'code': 'page_extraction_failed:2'},
        {'paper_id': 'paper-2', 'code': 'unreadable_pdf'}],
        'matches': [{'paper_id': pid, 'page': page, 'text': 'Evidence'}
                    for pid, page in [('paper-1', 1), ('paper-1', 2), ('paper-2', 1), ('paper-3', 1)]]}
    assert [(h.paper_id, h.page) for h in _hits(result)] == [('paper-1', 1), ('paper-3', 1)]
    tools = Tools()
    tools.search_fulltext = lambda *a, **k: {**result, 'next_offset': None}
    response = answer_with_tools(service(SimpleNamespace(model_name='unused')), tools,
        '所有包含 x 的内容', AnswerMode.auto)
    assert len(response.claims) == 2
    assert not response.tool_result['complete']
    assert not response.tool_result['extraction_complete']
    assert response.tool_result['pagination_complete']


def test_pagination_cap_is_not_complete_and_deadline_propagates():
    import time
    tools = Tools()
    def scan(term, offset, limit):
        assert time.monotonic() < tools.deadline <= time.monotonic() + 120
        return {'matches': [{'paper_id': 'paper-1', 'page': 1, 'text': f'match {i}'}
                            for i in range(offset, offset + limit)],
                'complete': True, 'occurrence_total': 650, 'document_total': 1,
                'next_offset': offset + limit}
    tools.search_fulltext = scan
    result = answer_with_tools(service(SimpleNamespace(model_name='unused')), tools,
        '所有包含 x 的内容', AnswerMode.auto)
    assert result.tool_result['returned_matches'] == 600
    assert result.tool_result['extraction_complete']
    assert not result.tool_result['pagination_complete']
    assert not result.tool_result['complete']
    assert result.tool_result['coverage_status'] == 'complete'
    assert result.status == 'partial'


def test_read_passage_retains_source_id():
    from sc_rag.tool_agent import _hits
    hit, = _hits({'paper_id': 'paper-ab12', 'alias': 'Paper', 'title': 'Title',
                  'page': 3, 'text': 'Raw passage', 'complete': True})
    assert hit.paper_id == 'paper-ab12'
    assert hit.page == 3
