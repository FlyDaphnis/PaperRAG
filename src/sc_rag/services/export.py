"""Fetch and render every page of a literal corpus search."""

from ..tools.access import CorpusRequestError


def _result_pages(tool, term, paper_ids):
    pages, offset = [], 0
    while True:
        result = tool.search_fulltext(term, paper_ids=paper_ids, offset=offset, limit=200)
        pages.append(result)
        next_offset = result.get("next_offset")
        if next_offset is None:
            if result.get("has_more") or result.get("truncated"):
                raise CorpusRequestError(409, "Search is capped; complete export unavailable")
            break
        if next_offset <= offset:
            raise CorpusRequestError(409, "Search pagination did not advance")
        offset = next_offset
    return pages


def export_fulltext(tool, term, paper_ids, index_version_id):
    pages = _result_pages(tool, term, paper_ids)
    first = pages[0]
    complete = all(page.get("complete") is True for page in pages)
    coverage = first.get("coverage", {})
    lines = [
        "# Full-text search results",
        "",
        f"Keyword: {term}",
        f"Index version: {index_version_id}",
        f"Occurrences: {first.get('occurrence_total', 0)}; matching documents: {first.get('document_total', 0)}",
        "All result pages fetched: yes",
        "Extraction coverage: " + ("complete" if complete else "INCOMPLETE"),
        f"Documents extracted: {coverage.get('documents_complete', 0)} / {coverage.get('document_total', 0)}; failed: {coverage.get('documents_failed', 0)}",
        "",
        "Coverage: extractable PDF text (including references) from papers in the current corpus snapshot; excludes unrecognized image/OCR text.",
        "",
    ]
    grouped = {}
    for result in pages:
        for hit in result.get("matches", []):
            grouped.setdefault(hit["paper_id"], []).append(hit)
    for paper_id, hits in grouped.items():
        lines.extend([f"## {hits[0].get('title') or paper_id}", f"Paper: {paper_id}", ""])
        by_page = {}
        for hit in hits:
            by_page.setdefault(hit["page"], []).append(hit)
        for page, snippets in by_page.items():
            lines.extend([f"### PDF page {page}", ""])
            for hit in snippets:
                lines.extend(
                    [f"Match characters: {hit.get('match_start', '?')}–{hit.get('match_end', '?')}", ""]
                )
                lines.extend("> " + line for line in hit.get("text", "").splitlines())
                lines.append("")
    errors = {
        (error.get("paper_id") or "", error.get("code") or "")
        for page in pages
        for error in page.get("errors", [])
    }
    if errors:
        lines.extend(["## Coverage notices", ""])
        lines.extend(f"- {paper}: {code}" for paper, code in sorted(errors))
    markdown = "\n".join(lines) + "\n"
    return {"markdown": markdown, "all_pages_fetched": True, "complete": complete}
