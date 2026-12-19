"""Stage immutable snapshots, switch the active version and retire unused versions."""

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from qdrant_client import QdrantClient
from sqlalchemy import select

from ..durable_files import sync_file
from ..models import ParentChunk
from ..persistence import index_versions, settings as pointers, runs, uid
from ..retrieval.dense import read_chunks
from ..retrieval.embeddings import SentenceTransformerEmbedder, OpenAICompatibleEmbedder
from ..retrieval.qdrant_store import manifest, validate_collection
from .indexing import build_collection, embedding_config
from .validation import validate_parents


def write_records(path, records):
    with Path(path).open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(record.model_dump_json() + "\n")
    sync_file(path)


class CorpusService:
    def __init__(self, db, settings, *, client=None, embedder=None):
        self.db, self.settings = db, settings
        self.client, self.embedder = client, embedder

    def dependencies(self, *, embeddings=True):
        values = self.settings.values
        if self.client is None:
            self.client = QdrantClient(
                url=values.get("SC_RAG_QDRANT_URL", "http://localhost:6333"),
                api_key=values.get("SC_RAG_QDRANT_API_KEY") or None,
            )
        if embeddings and self.embedder is None:
            provider = values.get("SC_RAG_EMBEDDING_PROVIDER", "local")
            if provider == "api":
                self.embedder = OpenAICompatibleEmbedder(
                    values.get("EMBED_BASE_URL", ""),
                    values.get("EMBED_API_KEY", ""),
                    values.get("EMBED_MODEL_NAME", ""),
                )
            elif provider == "local":
                self.embedder = SentenceTransformerEmbedder(
                    values.get("SC_RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
                )
            else:
                raise ValueError("Unknown embedding provider")

    def snapshot(self, connection, version_id=None):
        version_id = (
            version_id
            or connection.execute(
                select(pointers.c.value).where(pointers.c.key == "active_index_version")
            ).scalar()
        )
        if version_id is None:
            return None
        return dict(
            connection.execute(select(index_versions).where(index_versions.c.id == version_id))
            .mappings()
            .one()
        )

    @contextmanager
    def publication_lock(self):
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        with (self.settings.data_dir / "publication.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def publish(self, chunks, parents=(), *, collection=None):
        with self.publication_lock():
            with self.db.transaction() as c:
                previous = self.snapshot(c)
            prepared = self.prepare(chunks, parents, previous, collection=collection)
            with self.db.transaction() as c:
                return self.commit(c, prepared, previous)

    def prepare(self, chunks, parents, previous, *, collection=None):
        ident = uid()
        directory = self.settings.data_dir / "indexes" / ident
        directory.mkdir(parents=True)
        marker = {
            "id": ident,
            "collection": collection or "sc_rag_" + ident.replace("-", ""),
            "adopted": collection is not None,
        }
        (directory / "staging.json").write_text(json.dumps(marker))
        sync_file(directory / "staging.json")
        try:
            return self._prepare(chunks, parents, previous, collection=collection, ident=ident)
        except BaseException:
            try:
                self.discard(marker)
            except Exception:
                pass  # Durable marker allows the next GC to retry cleanup.
            raise

    def discard(self, marker):
        import shutil

        if not marker.get("adopted"):
            self.dependencies(embeddings=False)
            if self.client.collection_exists(marker["collection"]):
                self.client.delete_collection(marker["collection"])
        shutil.rmtree(self.settings.data_dir / "indexes" / marker["id"], ignore_errors=True)

    def _prepare(self, chunks, parents, previous, *, collection=None, ident=None):
        """Build under publication_lock, without any open database transaction."""
        parents = list(parents)
        validate_parents({p.parent_id: p for p in parents}, chunks)
        if chunks:
            self.dependencies()
        directory = self.settings.data_dir / "indexes" / ident
        config = self.settings.public_snapshot()
        embedding = embedding_config(self.settings, config, self.embedder)
        expected = manifest(chunks, self.embedder) if chunks else {"chunk_count": 0}
        adopted = collection is not None
        collection = collection or "sc_rag_" + ident.replace("-", "")
        if adopted:
            validate_collection(self.client.get_collection(collection), expected)
        elif chunks:
            build_collection(self.client, self.embedder, collection, chunks, expected, previous, embedding)
        if chunks and self.client.count(collection, exact=True).count != len(chunks):
            raise ValueError("Qdrant exact count differs from snapshot")
        write_records(directory / "chunks.jsonl", chunks)
        write_records(directory / "parents.jsonl", parents)
        payload = dict(
            chunks_path=str(directory / "chunks.jsonl"),
            parents_path=str(directory / "parents.jsonl"),
            collection=collection,
            manifest=expected,
            config_snapshot=config,
            embedding_config=embedding,
            embedding_provider=self.settings.values.get("SC_RAG_EMBEDDING_PROVIDER", "local"),
            embedding_model=embedding["resolved_model"],
            adopted=adopted,
        )
        return {"id": ident, "payload": payload}

    def commit(self, c, prepared, previous):
        current = self.snapshot(c)
        if (current or {}).get("id") != (previous or {}).get("id"):
            raise ValueError("Active corpus changed during publication")
        ident, payload = prepared["id"], prepared["payload"]
        c.execute(index_versions.insert().values(id=ident, status="ready", payload=payload))
        c.execute(pointers.delete().where(pointers.c.key == "previous_index_version"))
        if previous:
            c.execute(pointers.insert().values(key="previous_index_version", value=previous["id"]))
        c.execute(pointers.delete().where(pointers.c.key == "active_index_version"))
        c.execute(pointers.insert().values(key="active_index_version", value=ident))
        return {"id": ident, "payload": payload}

    def adopt(self, chunks_path, collection, parents_path=None, *, originals=None):
        """Idempotent adoption. originals maps paper_id to source PDF paths.

        Source PDFs are copied into managed storage and are never removed.
        Missing source files are represented explicitly, never fabricated.
        """
        import hashlib
        import shutil
        from ..persistence import documents, document_versions

        parents_path = Path(parents_path) if parents_path else Path(chunks_path).with_name("parents.jsonl")
        chunks = read_chunks(Path(chunks_path))
        parents = (
            [ParentChunk.model_validate_json(x) for x in parents_path.read_text().split("\n") if x.strip()]
            if parents_path.exists()
            else []
        )
        with self.publication_lock():
            with self.db.transaction() as c:
                previous = self.snapshot(c)
            self.dependencies()
            expected = manifest(chunks, self.embedder)
            if (
                previous
                and previous["payload"].get("adopted")
                and previous["payload"].get("collection") == collection
                and previous["payload"].get("manifest") == expected
            ):
                return previous
            prepared = self.prepare(chunks, parents, previous, collection=collection)
            records = []
            for paper_id in dict.fromkeys(x.paper_id for x in chunks):
                chunk = next(x for x in chunks if x.paper_id == paper_id)
                ident = uid()
                source = (originals or {}).get(paper_id)
                payload = {
                    "adopted": True,
                    "source_available": bool(source),
                    "alias": chunk.alias,
                    "title": chunk.title,
                }
                digest = None
                if source:
                    source = Path(source).resolve()
                    digest = hashlib.sha256(source.read_bytes()).hexdigest()
                    target = self.settings.data_dir / "originals" / (ident + ".pdf")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    sync_file(target)
                    payload.update(original_path=str(target), source_path=str(source), content_hash=digest)
                records.append((ident, paper_id, chunk.title, payload, digest))
            with self.db.transaction() as c:
                result = self.commit(c, prepared, previous)
                for ident, paper_id, title, payload, digest in records:
                    existing = c.execute(
                        select(documents.c.id).where(documents.c.paper_id == paper_id)
                    ).scalar()
                    if existing:
                        continue
                    c.execute(
                        documents.insert().values(
                            id=ident,
                            paper_id=paper_id,
                            filename=title + ".pdf",
                            status="ready",
                            payload=payload,
                        )
                    )
                    c.execute(
                        document_versions.insert().values(
                            document_id=ident,
                            status="ready",
                            content_hash=digest,
                            parser="adopted",
                            payload={**payload, "index_version_id": result["id"]},
                        )
                    )
                return result

    def cleanup(self):
        # Reader byte capture uses the same SQLite lock as file removal. Remote
        # collection deletion happens afterwards, under only the publication lock.
        remote = []
        with self.publication_lock():
            with self.db.transaction() as c:
                retained = set(
                    c.execute(
                        select(pointers.c.value).where(
                            pointers.c.key.in_(["active_index_version", "previous_index_version"])
                        )
                    ).scalars()
                )
                retained.update(
                    c.execute(
                        select(runs.c.index_version_id).where(runs.c.status.in_(["pending", "running"]))
                    ).scalars()
                )
                rows = list(
                    c.execute(select(index_versions).where(index_versions.c.status != "retired")).mappings()
                )
                retained_collections = {r["payload"]["collection"] for r in rows if r["id"] in retained}
                for row in rows:
                    if row["id"] in retained:
                        continue
                    payload = row["payload"]
                    if not payload.get("adopted") and payload["collection"] not in retained_collections:
                        remote.append((row["id"], payload["collection"]))
                    for field in ("chunks_path", "parents_path"):
                        path = Path(payload[field]).resolve()
                        if path.is_relative_to((self.settings.data_dir / "indexes").resolve()):
                            path.unlink(missing_ok=True)
                    # Keep provenance and FK for historical runs, whose result
                    # already contains immutable evidence; release large artifacts.
                    c.execute(
                        index_versions.update()
                        .where(index_versions.c.id == row["id"])
                        .values(status="cleanup_pending", payload={**payload, "artifacts_deleted": True})
                    )
            if remote:
                self.dependencies(embeddings=False)
                for ident, collection in remote:
                    if self.client.collection_exists(collection):
                        self.client.delete_collection(collection)
                    with self.db.transaction() as c:
                        c.execute(
                            index_versions.update()
                            .where(index_versions.c.id == ident)
                            .values(status="retired")
                        )
            with self.db.transaction() as c:
                registered = set(c.execute(select(index_versions.c.id)).scalars())
                for row in rows:
                    if row["id"] not in retained and not any(ident == row["id"] for ident, _ in remote):
                        c.execute(
                            index_versions.update()
                            .where(index_versions.c.id == row["id"])
                            .values(status="retired")
                        )
            for marker in (self.settings.data_dir / "indexes").glob("*/staging.json"):
                data = json.loads(marker.read_text())
                if data["id"] not in registered:
                    self.discard(data)
