"""Exercise real SDK discovery and calls in a separate stdio process."""
import asyncio
import hashlib
import sys

import pytest

pytest.importorskip("mcp")
import pymupdf
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from sc_rag.models import Chunk
from sc_rag.persistence import Database, documents, document_versions, index_versions, settings


def test_stdio_corpus_lifecycle(tmp_path):
    env = tmp_path / ".env"
    env.write_text("SC_RAG_DATA_DIR=managed\nSC_RAG_RERANK_PROVIDER=none\n")
    root = tmp_path / "managed"
    directory = root / "indexes" / "one"
    directory.mkdir(parents=True)
    db = Database(root / "sc_rag.sqlite3")
    db.initialize()
    original = root / "originals" / "doc.pdf"
    original.parent.mkdir()
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "Example keyword.\nReferences\nKeyword again.")
        pdf.save(original)
    chunks = directory / "chunks.jsonl"
    chunks.write_text(Chunk(chunk_id="c1", paper_id="p1", title="Example",
                            alias="Example", page=1, text="Example keyword.").model_dump_json())
    with db.transaction() as c:
        c.execute(index_versions.insert().values(id="one", status="ready",
                  payload={"chunks_path":str(chunks), "collection":"example"}))
        c.execute(settings.insert().values(key="active_index_version", value="one"))
        c.execute(documents.insert().values(id="doc", paper_id="p1", status="ready"))
        c.execute(document_versions.insert().values(document_id="doc", status="ready",
                  content_hash=hashlib.sha256(original.read_bytes()).hexdigest(),
                  payload={"original_path":str(original), "index_version_id":"one"}))

    async def exercise():
        params = StdioServerParameters(command=sys.executable, args=[
            "-m", "sc_rag.mcp_server", "--env-file", str(env)], cwd=str(tmp_path.parent))
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {"search_papers", "search_fulltext", "read_passages"}
            assert all(t.annotations.readOnlyHint for t in tools)

            async def call(name, **args):
                result = await client.call_tool(name, args)
                assert not result.isError, result.content
                assert result.structuredContent is not None, result.content
                return result.structuredContent

            papers = await call("search_papers", query="keyword")
            assert papers["papers"][0]["paper_id"] == "p1"
            first = await call("search_fulltext", term="keyword", limit=1)
            assert first["occurrence_total"] == 2 and first["document_total"] == 1
            cursor = dict(term="keyword", offset=first["next_offset"],
                          index_version_id=first["index_version_id"], search_token=first["search_token"])
            second = await call("search_fulltext", **cursor)
            assert second["matches"][0]["match_start"] > first["matches"][0]["match_start"]
            page = await call("read_passages", paper_id="p1", page=1, index_version_id="one")
            assert "References" in page["text"]
            assert (await client.call_tool("read_passages", {"paper_id":"p1", "page":0})).isError
            assert (await client.call_tool("search_fulltext", {"term":"  "})).isError
            with db.transaction() as c:
                c.execute(documents.update().values(deleted_at="now"))
            assert (await client.call_tool("search_fulltext", cursor)).isError
            assert not (await call("search_fulltext", term="keyword"))["matches"]
            assert not (await call("search_papers", query="keyword"))["papers"]
            assert not (await call("read_passages", paper_id="p1", page=1)).get("text")
            assert (await client.call_tool("read_passages", {"paper_id":"p1","page":1,
                                                             "index_version_id":"other"})).isError

    try:
        asyncio.run(asyncio.wait_for(exercise(), timeout=25))
    finally:
        db.engine.dispose()
