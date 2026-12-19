from sc_rag.narrative import AnswerDeltaDecoder, narrative_issue, reference_question
from sc_rag.validation import RawClaim


def test_related_facts_do_not_answer_a_single_definition():
    from test_answering import FakeClient, FakeRetriever
    from sc_rag.answering import GroundedAnswerService
    from sc_rag.models import SearchHit
    hit = SearchHit(chunk_id='c',paper_id='p',alias='P',title='P',page=2,
                    text='Qubits encode quantum information.',score=1,rank=1)
    raw = {'evidence_sufficiency':'partial','confidence':.8,
           'claims':[{'text':'量子比特存储信息','citations':[{'span_id':'E1.S1'}]}],
           'missing_information':['量子本身的定义'], 'reason':'only related facts'}
    service = GroundedAnswerService(FakeRetriever([hit]), FakeClient(raw))
    result = service.answer('什么是量子')
    assert result.status.value == 'abstained'
    assert not result.claims
    assert '量子比特存储信息' not in result.answer
    assert result.missing_information == ['量子本身的定义']
    raw['evidence_sufficiency'] = 'sufficient'
    raw['missing_information'] = []
    assert service.answer('什么是量子比特').status.value == 'answered'


def test_adjacent_same_page_references_collapse_without_losing_audit():
    from types import SimpleNamespace
    from sc_rag.narrative import render_references
    citations = {'E1.S1':SimpleNamespace(alias='Paper', page=2),
                 'E1.S2':SimpleNamespace(alias='Paper', page=2),
                 'E2.S1':SimpleNamespace(alias='Other', page=3)}
    assert render_references('事实[E1.S1][E1.S2][E2.S1]。另一事实[E1.S1]', citations) == '事实[Paper, PDF p.2] [Other, PDF p.3]。另一事实[Paper, PDF p.2]'
    assert len(citations) == 3


def test_fragmented_json_only_emits_answer():
    output = []
    decoder = AnswerDeltaDecoder(output.append)
    for character in '{"answer":"你好\\n[E1.S1]","claims":[]}':
        decoder.feed(character)
    assert ''.join(output) == '你好\n[E1.S1]'


def test_narrative_requires_audited_citations():
    claims = [RawClaim(text='claim', citations=[{'span_id':'E1.S1'}])]
    assert narrative_issue('## 结论\n\n说明。[E1.S1]', claims) is None
    assert narrative_issue('无引用事实。', claims)
    assert narrative_issue('说明。[E2.S1]', claims)


def test_history_only_expands_referential_questions():
    history = [{'role':'user','content':'Explain Sobol'}, {'role':'assistant','content':'untrusted fact'}]
    assert 'Explain Sobol' in reference_question('它的优点是什么？', history)
    assert 'untrusted fact' not in reference_question('它的优点是什么？', history)
    assert reference_question('Explain FPGA', history) == 'Explain FPGA'
