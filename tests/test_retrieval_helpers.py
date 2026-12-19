from sc_rag.models import SearchHit
from sc_rag.retrieval_helpers import deduplicate, mmr_order, merge_parents
from sc_rag.parent_child import build_document_chunks
from sc_rag.evidence import select_evidence, ContextBudget, split_evidence_spans


def hit(id, text, score=1, paper='p'):
    return SearchHit(chunk_id=id, paper_id=paper, alias=paper, title=paper, page=1,
                     text=text, score=score, rank=1)


def test_signature_preserves_sources_and_numbers():
    hits = [hit('a', 'Value 10'), hit('b', ' value   10 '), hit('c', 'Value 11'),
            hit('d', 'Value 10', paper='q'), hit('e', 'not Value 10')]
    result = deduplicate(hits)
    assert len(result) == 4
    assert 'b' in result[0].matched_child_ids
    assert len(hits[0].matched_child_ids) == 0


def test_mmr_is_stable_and_diversifies_ties():
    hits = [hit('a', 'abc def ghi'), hit('b', 'abc def ghi'), hit('c', 'xyz uvw rst')]
    assert [h.chunk_id for h in mmr_order(hits)] == ['a', 'c', 'b']


def test_parent_merge_retains_source_pages_and_budget():
    parents, children = build_document_chunks([(1, ' '.join(f'word{i}' for i in range(90))),
                                               (2, ' '.join(f'next{i}' for i in range(90)))],
        'p', 'P', 'Paper', parent_chars=512, child_chars=128, chunk_overlap=50)
    hits = []
    for parent in parents:
        child = next(c for c in children if c.parent_id == parent.parent_id)
        hits.append(SearchHit(**child.model_dump(), score=1, rank=1, parent_context=parent))
    merged = merge_parents(hits)
    assert len(merged) == 1
    assert len(merged[0].matched_child_ids) == len(parents)
    evidence = select_evidence(hits, ContextBudget(max_total_chars=700))
    assert sum(len(e.text) for e in evidence) <= 700
    assert {s.hit.page for s in split_evidence_spans(evidence)} == {1, 2}
    assert all(s.text in merged[0].parent_context.text for s in split_evidence_spans(evidence))
