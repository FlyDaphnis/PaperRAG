"""Coordinate managed uploads, rebuilds and publication under a worker lease."""

import hashlib
import json
import logging
from pathlib import Path

import fitz

from ..durable_files import sync_file
from ..ingestion.parsers import parse_pdf
from ..ingestion.parent_child import build_document_chunks
from ..ingestion.publication import CorpusService
from ..models import ParentChunk
from ..repositories import documents as records
from ..repositories.indexes import deleted_papers
from ..repositories.jobs import claim_job, owns_job
from ..repositories.schema import jobs, uid
from ..retrieval.dense import read_chunks


def _validate_upload(filename, content, limit):
    if (
        not filename
        or any(char in filename for char in ("/", "\\", "\x00"))
        or Path(filename).suffix.lower() != ".pdf"
    ):
        raise ValueError("A safe PDF filename is required")
    if len(content) > limit:
        raise ValueError("PDF exceeds upload limit")
    if not content.startswith(b"%PDF-"):
        raise ValueError("Input is not a PDF")
    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass or pdf.is_encrypted or pdf.is_repaired or not pdf.page_count:
                raise ValueError()
    except Exception:
        raise ValueError("Invalid, encrypted or corrupt PDF") from None


def _retain_snapshot(snapshot, excluded, parents, chunks):
    if not snapshot:
        return parents, chunks
    payload = snapshot["payload"]
    previous = read_chunks(Path(payload["chunks_path"]))
    lines = Path(payload["parents_path"]).read_text().split("\n")
    existing = [ParentChunk.model_validate_json(line) for line in lines if line.strip()]
    return (
        [parent for parent in existing if parent.paper_id not in excluded] + parents,
        [chunk for chunk in previous if chunk.paper_id not in excluded] + chunks,
    )


class DocumentService:
    def __init__(self, db, settings, *, corpus=None):
        self.db, self.settings = db, settings
        self.corpus = corpus or CorpusService(db, settings)

    def _parser(self, parser):
        parser = parser or self.settings.parser
        if parser not in ("pymupdf", "weknora", "docreader"):
            raise ValueError("Unknown parser")
        return parser

    def get_document(self, ident):
        with self.db.engine.connect() as connection:
            return records.detail(connection, ident)

    def list_documents(self):
        with self.db.engine.connect() as connection:
            return records.list_documents(connection)

    def upload(self, filename, content, *, parser=None):
        parser = self._parser(parser)
        _validate_upload(filename, content, self.settings.upload_limit_mib * 1024**2)
        checksum = hashlib.sha256(content).hexdigest()
        with self.db.transaction() as connection:
            existing = records.existing_document(connection, checksum)
            if existing:
                return records.detail(connection, existing)
            ident = uid()
            original = self.settings.data_dir / "originals" / (ident + ".pdf")
            original.parent.mkdir(parents=True, exist_ok=True)
            with original.open("xb") as stream:
                stream.write(content)
            sync_file(original)
            records.insert_document(connection, ident, filename, original, checksum)
            records.enqueue(connection, ident, checksum, parser, original, self.settings.public_snapshot())
            return records.detail(connection, ident)

    def rebuild(self, ident, *, parser=None):
        parser = self._parser(parser)
        with self.db.transaction() as connection:
            doc = records.detail(connection, ident)
            if doc["deleted_at"]:
                raise ValueError("Document is deleted")
            if not doc["payload"].get("original_path"):
                raise ValueError("Original PDF is unavailable; supply it when adopting")
            if any(job["status"] in ("pending", "running") for job in doc["jobs"]):
                raise ValueError("Document already has a pending job")
            records.enqueue(
                connection,
                ident,
                doc["payload"]["content_hash"],
                parser,
                doc["payload"]["original_path"],
                self.settings.public_snapshot(),
            )
            return records.detail(connection, ident)

    def delete(self, ident):
        with self.db.transaction() as connection:
            doc = records.detail(connection, ident)
            if not doc["deleted_at"]:
                records.schedule_deletion(connection, ident, self.settings.public_snapshot())
            return records.detail(connection, ident)

    def _fence(self, connection):
        if not owns_job(connection, self._execution_job):
            raise ValueError("Worker lease was lost")

    def _stage(self, doc, version_id, stage):
        with self.db.transaction() as connection:
            self._fence(connection)
            records.set_stage(connection, doc, version_id, stage)

    def _parse_version(self, doc, version, settings):
        from ..tools.corpus import cache_original

        if doc["deleted_at"]:
            raise ValueError("Document is deleted")
        self._stage(doc, version["id"], "parsing")
        parsed = parse_pdf(
            Path(version["payload"]["original_path"]),
            parser="docreader" if version["parser"] == "weknora" else version["parser"],
            docreader_address=settings.docreader_address,
            timeout=settings.parser_timeout,
        )
        directory = (
            settings.data_dir / "versions" / version["id"] / (self._execution_job["claim_token"] or uid())
        )
        directory.mkdir(parents=True, exist_ok=True)
        coverage = cache_original(settings, version)
        warnings = list(parsed.warnings)
        if not coverage["complete"]:
            warnings.append("Full-text coverage incomplete: " + ", ".join(coverage["errors"]))
        if parsed.attachments:
            warnings.append("Attachment bytes were not persisted")
        parsed_path = directory / "parsed.json"
        artifact = dict(
            pages=parsed.pages,
            parser=parsed.parser,
            version=parsed.version,
            warnings=warnings,
            attachment_count=len(parsed.attachments),
        )
        parsed_path.write_text(json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
        sync_file(parsed_path)
        self._stage(doc, version["id"], "chunking")
        name = Path(doc["filename"]).stem
        parents, chunks = build_document_chunks(
            parsed.pages,
            doc["paper_id"],
            doc["payload"].get("alias", name),
            doc["payload"].get("title", name),
        )
        if not chunks:
            raise ValueError("Document has no searchable text")
        self._stage(doc, version["id"], "indexing")
        metadata = dict(
            parser_version=parsed.version,
            chunking_version=chunks[0].chunking_version,
            raw_coverage=coverage,
            parsed_path=str(parsed_path),
            warnings=warnings,
            attachment_count=len(parsed.attachments),
        )
        return parents, chunks, metadata

    def _publish(self, doc, version, parents, chunks, metadata):
        with self.db.transaction() as connection:
            snapshot = self.corpus.snapshot(connection)
            excluded = deleted_papers(connection) | {doc["paper_id"]}
        parents, chunks = _retain_snapshot(snapshot, excluded, parents, chunks)
        result = self.corpus.prepare(chunks, parents, snapshot)
        with self.db.transaction() as connection:
            self._fence(connection)
            latest = records.detail(connection, doc["id"])
            if version and latest["deleted_at"]:
                raise ValueError("Document was deleted")
            self.corpus.commit(connection, result, snapshot)
            if version:
                records.publish_version(
                    connection, doc, version, dict(index_version_id=result["id"], **metadata)
                )

    def _remove_managed_copy(self, doc):
        with self.db.transaction() as connection:
            self._fence(connection)
        original = doc["payload"].get("original_path")
        if original:
            path = Path(original).resolve()
            if path.is_relative_to((self.settings.data_dir / "originals").resolve()):
                path.unlink(missing_ok=True)
        with self.db.transaction() as connection:
            self._fence(connection)
            records.mark_deleted(connection, doc["id"])

    def execute(self, job_id, *, claim_token=None):
        if claim_token is None:
            claimed = claim_job(self.db, job_id)
            if claimed is None:
                raise ValueError("Worker lease is required")
            claim_token = claimed["claim_token"]
        job = self.db.get_row(jobs, job_id)
        if not job or job["status"] != "running" or job["claim_token"] != claim_token:
            raise ValueError("Worker lease was lost")
        doc = self.get_document(job["payload"]["document_id"])
        version_id = job["payload"].get("document_version_id")
        version = next((item for item in doc["versions"] if item["id"] == version_id), None)
        self._execution_job = job
        settings = self.settings.with_snapshot(job["payload"].get("config_snapshot", {}))
        self.corpus.settings = settings
        if job["kind"] != "cleanup" and version is None:
            raise ValueError("Missing document version")
        if version and version["status"] == "ready":
            return doc
        try:
            prepared = self._parse_version(doc, version, settings) if version else ([], [], {})
            with self.corpus.publication_lock():
                self._publish(doc, version, *prepared)
                if job["kind"] == "cleanup":
                    self._remove_managed_copy(doc)
            try:
                self.corpus.cleanup()
            except Exception:
                logging.getLogger(__name__).warning("Corpus GC remains pending", exc_info=True)
            return self.get_document(doc["id"])
        except Exception:
            if version:
                with self.db.transaction() as connection:
                    if owns_job(connection, job):
                        records.set_stage(connection, doc, version["id"], "failed")
            raise
