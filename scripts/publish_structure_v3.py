"""One-time managed rebuild of the validated 61-paper snapshot. Resume via vector cache."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import random
import time
import urllib.error

os.environ["SC_RAG_LANGFUSE_ENABLED"] = "false"
import numpy as np
from sqlalchemy import select
from sc_rag.ingestion.publication import CorpusService
from sc_rag.retrieval.dense import read_chunks
from sc_rag.retrieval.embeddings import passage_text
from sc_rag.durable_files import sync_file
from sc_rag.operations import backup
from sc_rag.ingestion.parent_child import build_document_chunks
from sc_rag.ingestion.parsers import parse_pdf
from sc_rag.persistence import Database, documents, document_versions, jobs, uid
from sc_rag.retrieval.qdrant_store import (
    QdrantDenseIndex,
    validate_collection,
    normalized_vectors,
)
from sc_rag.retrieval.bm25 import BM25Index
from sc_rag.settings import Settings

OUT = Path("reports/structure-v3-eval")
FROZEN = json.loads(Path("data/eval/lidar-blind60/manifest.json").read_text())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(db, corpus):
    current = corpus.snapshot(db)
    if current["id"] != FROZEN["version"]:
        raise RuntimeError("Active index changed")
    if db.execute(
        select(jobs.c.id).where(
            jobs.c.queue == "ingest", jobs.c.status.in_(["pending", "running"])
        )
    ).first():
        raise RuntimeError("Ingest queue busy")
    docs = (
        db.execute(
            select(documents)
            .where(documents.c.deleted_at.is_(None))
            .order_by(documents.c.filename)
        )
        .mappings()
        .all()
    )
    if [
        (d["paper_id"], d["filename"], d["payload"]["content_hash"], d["status"])
        for d in docs
    ] != [(p["id"], p["file"], p["sha256"], "ready") for p in FROZEN["papers"]]:
        raise RuntimeError("Corpus changed")
    return current, docs


class Cached:
    def __init__(self, model, settings, dim):
        self.model, self.model_name, self.dim = model, model.model_name, dim
        self.root = (
            settings.data_dir
            / "embedding-cache"
            / sha((self.model_name + settings.values["EMBED_BASE_URL"]).encode())
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.model.batch_size = 10

    def path(self, text):
        return self.root / (sha(text.encode()) + ".npy")

    def fill(self, batch):
        for i in range(7):
            try:
                values = normalized_vectors(self.model.encode(batch), len(batch))
                break
            except (RuntimeError, TimeoutError, ConnectionError) as exc:
                cause = exc.__cause__
                code = getattr(cause, "code", None)
                if code in (400, 401, 402, 403, 404) or i == 6:
                    raise RuntimeError(
                        f"Embedding request failed, HTTP {code}"
                    ) from None
                time.sleep(2**i + random.random())
        if values.shape[1] != self.dim:
            raise ValueError("Model dimensions changed")
        for text, vector in zip(batch, values, strict=True):
            path = self.path(text)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.save(f, vector, allow_pickle=False)
            tmp.replace(path)
        return len(batch)

    def encode(self, texts):
        values = np.array([np.load(self.path(x), allow_pickle=False) for x in texts])
        if values.shape != (len(texts), self.dim):
            raise ValueError("Wrong vector cache dimensions")
        return values


def main():
    s = Settings.load(Path(".env"))
    db = Database(s.database_path)
    service = CorpusService(db, s)
    with db.transaction() as c:
        old, docs = check(c, service)
    service.dependencies()
    client = service.client
    payload = old["payload"]
    info = client.get_collection(payload["collection"])
    if (
        s.values["SC_RAG_EMBEDDING_PROVIDER"] != "api"
        or service.embedder.model_name != "text-embedding-v4"
    ):
        raise ValueError("Unexpected embedding provider")
    validate_collection(info, payload["manifest"])
    if (
        client.count(payload["collection"], exact=True).count
        != payload["manifest"]["chunk_count"]
    ):
        raise ValueError("Old snapshot incomplete")
    backup_path = backup(s)
    staging = s.data_dir / "replacements" / uid()
    staging.mkdir(parents=True)
    parents, chunks, versions = [], [], []
    for d in docs:
        p = d["payload"]
        path = Path(p["original_path"]).resolve()
        if (
            not path.is_relative_to(s.data_dir.resolve())
            or sha(path.read_bytes()) != p["content_hash"]
        ):
            raise ValueError("Original changed")
        parsed = parse_pdf(path)
        ps, cs = build_document_chunks(
            parsed.pages, d["paper_id"], p["alias"], p["title"]
        )
        parsed_path = staging / (d["paper_id"] + ".json")
        parsed_path.write_text(
            json.dumps(
                dict(
                    pages=parsed.pages,
                    parser=parsed.parser,
                    version=parsed.version,
                    warnings=parsed.warnings,
                ),
                ensure_ascii=False,
            )
        )
        sync_file(parsed_path)
        versions.append(
            dict(
                document_id=d["id"],
                status="ready",
                parser=parsed.parser,
                content_hash=p["content_hash"],
                payload=dict(
                    p,
                    parsed_path=str(parsed_path),
                    chunking_version=cs[0].chunking_version,
                    parser_version=parsed.version,
                    warnings=parsed.warnings,
                ),
            )
        )
        parents.extend(ps)
        chunks.extend(cs)
    preview = BM25Index.from_jsonl(Path("artifacts/preview/structure-v3/chunks.jsonl"))
    if chunks != preview.chunks or {p.parent_id: p for p in parents} != preview.parents:
        raise ValueError("Rebuild differs from approved preview")
    del preview
    cache = Cached(service.embedder, s, info.config.params.vectors.size)
    old_texts = {passage_text(x) for x in read_chunks(Path(payload["chunks_path"]))}
    texts = list(dict.fromkeys(map(passage_text, chunks)))
    missing = [t for t in texts if not cache.path(t).exists()]
    print(
        "verified",
        len(docs),
        len(chunks),
        "distinct",
        len(texts),
        "new",
        len(set(texts) - old_texts),
        "uncached",
        len(missing),
        flush=True,
    )
    if missing:
        done = cache.fill(missing[:10])
        print("first batch", done, flush=True)
        with ThreadPoolExecutor(max_workers=10) as pool:
            pending = [
                pool.submit(cache.fill, missing[i : i + 10])
                for i in range(10, len(missing), 10)
            ]
            try:
                for f in as_completed(pending):
                    done += f.result()
                    if done % 500 < 10 or done == len(missing):
                        print("cached", done, "/", len(missing), flush=True)
            finally:
                for f in pending:
                    f.cancel()
    service.embedder = cache
    print("building isolated collection", flush=True)
    with service.publication_lock():
        with db.transaction() as c:
            check(c, service)
        prep = service.prepare(chunks, parents, old)
        p = prep["payload"]
        index = BM25Index.from_jsonl(Path(p["chunks_path"]))
        dense = QdrantDenseIndex(index.chunks, cache.model, client, p["collection"])
        if (
            not dense.search("OpenPCDet", 3).hits
            or not index.search("OpenPCDet", 3).hits
        ):
            raise RuntimeError("Retrieval smoke check failed")
        if {v["document_id"] for v in versions} != {d["id"] for d in docs}:
            raise ValueError("Inconsistent source versions")
        with db.transaction() as c:
            _, latest = check(c, service)
            if [d["id"] for d in latest] != [d["id"] for d in docs]:
                raise RuntimeError("Document identities changed")
            service.commit(c, prep, old)
            for v in versions:
                v["payload"]["index_version_id"] = prep["id"]
                c.execute(document_versions.insert().values(**v))
    record = dict(
        previous=old["id"],
        active=prep["id"],
        backup=backup_path.name,
        collection=p["collection"],
        manifest=p["manifest"],
        documents=len(versions),
        parents=len(parents),
        distinct=len(texts),
        new=len(set(texts) - old_texts),
        uncached=len(missing),
        dimension=cache.dim,
    )
    (OUT / "publication.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    client.close()
    db.engine.dispose()


if __name__ == "__main__":
    main()
