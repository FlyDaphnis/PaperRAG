import unittest

from sc_rag.models import SearchHit, SearchResponse
from sc_rag.runtime import FilteredRetriever, EmptyRetriever
from pathlib import Path
import tempfile
from unittest.mock import patch


class RuntimeTests(unittest.TestCase):
    def test_deleted_papers_are_filtered_before_limiting(self):
        hits = [SearchHit(chunk_id=str(index),paper_id=paper,alias=paper,title=paper,page=1,
                          text='evidence',score=1,rank=index+1) for index,paper in enumerate(['deleted','live'])]

        class Retriever:
            def search(self, query, limit):
                return SearchResponse(query=query,expanded_query=query,hits=hits[:limit])

        result = FilteredRetriever(Retriever(), {'deleted'}, 2).search('test',1)
        self.assertEqual([hit.paper_id for hit in result.hits], ['live'])

    def test_empty_corpus_is_valid(self):
        self.assertEqual(EmptyRetriever().search('test').hits, [])

    def test_managed_bm25_pins_active_snapshot_and_filters_deleted(self):
        from sc_rag.persistence import Database, index_versions, settings, documents
        from sc_rag.runtime import load_managed_bm25
        from sc_rag.models import Chunk
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            database = Database(path / 'state.sqlite')
            database.initialize()
            chunks = path / 'chunks.jsonl'
            chunks.write_text('\n'.join(Chunk(chunk_id=paper, paper_id=paper, alias=paper,
                             title=paper, page=1, text='evidence\u2028test\u0085text').model_dump_json()
                             for paper in ['live', 'deleted']))
            with database.transaction() as connection:
                connection.execute(index_versions.insert().values(id='snapshot',status='ready',payload={'chunks_path':str(chunks)}))
                connection.execute(settings.insert().values(key='active_index_version',value='snapshot'))
                connection.execute(documents.insert().values(paper_id='deleted',deleted_at='now'))
            index = load_managed_bm25(database)
            self.assertEqual([hit.paper_id for hit in index.search('evidence').hits], ['live'])
            chunks.unlink()
            self.assertEqual([hit.paper_id for hit in index.search('evidence').hits], ['live'])
            database.engine.dispose()
