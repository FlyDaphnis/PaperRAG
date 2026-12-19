"""Read a consistent local index and apply document exclusions to every search path."""

from ..models import Chunk, ParentChunk, SearchResponse
from ..repositories.indexes import capture_active_index
from ..retrieval.bm25 import BM25Index


class EmptyRetriever:
    name = "empty"
    chunks = ()
    parents = {}

    def search(self, query, limit=8):
        return SearchResponse(query=query, expanded_query=query, hits=[])

    def search_alias(self, query, alias, limit=1):
        return self.search(query, limit)


def load_managed_bm25(database):
    """Capture corpus bytes and deletion visibility together, then build outside the lock."""
    snapshot = capture_active_index(database)
    if snapshot is None:
        return EmptyRetriever()
    chunk_text, parent_text, excluded = snapshot
    chunks = [Chunk.model_validate_json(line) for line in chunk_text.split("\n") if line.strip()]
    if not chunks:
        return EmptyRetriever()
    parents = [ParentChunk.model_validate_json(line) for line in parent_text.split("\n") if line.strip()]
    index = BM25Index(chunks, parents={parent.parent_id: parent for parent in parents})
    return FilteredRetriever(index, excluded, len(chunks)) if excluded else index


class FilteredRetriever:
    def __init__(self, inner, excluded, total):
        self.inner = inner
        self.excluded = frozenset(excluded)
        self.total = total

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _filter(self, response, limit):
        response.hits = [hit for hit in response.hits if hit.paper_id not in self.excluded][:limit]
        for rank, hit in enumerate(response.hits, 1):
            hit.rank = rank
        return response

    def search(self, query, limit=8, *, paper_ids=None):
        if paper_ids is not None:
            return self._filter(self.inner.search(query, limit, paper_ids=paper_ids - self.excluded), limit)
        return self._filter(self.inner.search(query, self.total if self.excluded else limit), limit)

    def search_alias(self, query, alias, limit=1):
        return self._filter(
            self.inner.search_alias(query, alias, self.total if self.excluded else limit), limit
        )


def filter_documents(retriever, excluded_paper_ids):
    if not excluded_paper_ids:
        return retriever
    if not hasattr(retriever, "bm25"):
        return FilteredRetriever(retriever, excluded_paper_ids, len(retriever.chunks))
    total = len(retriever.bm25.chunks)
    retriever.bm25 = FilteredRetriever(retriever.bm25, excluded_paper_ids, total)
    retriever.dense = FilteredRetriever(retriever.dense, excluded_paper_ids, total)
    return retriever
