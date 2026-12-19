"""Search and export original text from a pinned corpus version."""

from fastapi import APIRouter, HTTPException, Query

from ..services.export import export_fulltext
from . import managed

router = APIRouter()


def corpus_request(index_version_id, operation, *, term, paper_ids, search_token=None):
    from ..tools.access import CorpusRequestError, run_corpus_request

    try:
        return run_corpus_request(
            managed.get_database(),
            managed.get_settings(),
            index_version_id,
            operation,
            term=term,
            paper_ids=paper_ids,
            search_token=search_token,
        )
    except CorpusRequestError as error:
        raise HTTPException(error.status, error.detail) from None


@router.get("/corpus/fulltext")
def corpus_fulltext(
    term: str = Query(min_length=1, max_length=1000),
    index_version_id: str | None = None,
    search_token: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    paper_ids: list[str] | None = Query(default=None),
):
    paper_ids = sorted(set(paper_ids)) if paper_ids is not None else None
    if offset and (not index_version_id or not search_token):
        raise HTTPException(422, "Pagination requires index_version_id and search_token")
    if not term.strip():
        raise HTTPException(422, "Keyword must not be blank")
    return corpus_request(
        index_version_id,
        lambda tool: tool.search_fulltext(term, paper_ids=paper_ids, offset=offset, limit=limit),
        term=term,
        paper_ids=paper_ids,
        search_token=search_token,
    )


@router.get("/corpus/fulltext/export")
def corpus_fulltext_export(
    term: str = Query(min_length=1, max_length=1000),
    index_version_id: str = Query(min_length=1),
    search_token: str = Query(min_length=1),
    paper_ids: list[str] | None = Query(default=None),
):
    paper_ids = sorted(set(paper_ids)) if paper_ids is not None else None

    def export(tool):
        return export_fulltext(tool, term, paper_ids, index_version_id)

    return corpus_request(index_version_id, export, term=term, paper_ids=paper_ids, search_token=search_token)
