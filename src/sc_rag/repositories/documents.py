"""Document and version state changes inside the caller's transaction."""

from sqlalchemy import select

from .schema import documents, document_versions, jobs, now, uid


def detail(connection, ident):
    row = connection.execute(select(documents).where(documents.c.id == ident)).mappings().first()
    if row is None:
        raise KeyError(ident)
    result = dict(row)
    versions = (
        select(document_versions)
        .where(document_versions.c.document_id == ident)
        .order_by(document_versions.c.created_at)
    )
    result["versions"] = [dict(version) for version in connection.execute(versions).mappings()]
    records = connection.execute(select(jobs).order_by(jobs.c.created_at)).mappings()
    result["jobs"] = [dict(job) for job in records if job["payload"].get("document_id") == ident]
    for job in result["jobs"]:
        job.pop("claim_token", None)
    if result["jobs"]:
        result["job_id"] = result["jobs"][-1]["id"]
    return result


def list_documents(connection):
    ids = connection.execute(select(documents.c.id)).scalars().all()
    return [detail(connection, ident) for ident in ids]


def existing_document(connection, checksum):
    return connection.execute(
        select(documents.c.id)
        .join(document_versions)
        .where(
            document_versions.c.content_hash == checksum,
            documents.c.deleted_at.is_(None),
        )
    ).scalar()


def insert_document(connection, ident, filename, original, checksum):
    connection.execute(
        documents.insert().values(
            id=ident,
            paper_id=ident,
            filename=filename,
            status="queued",
            payload={"original_path": str(original), "content_hash": checksum},
        )
    )


def enqueue(connection, ident, checksum, parser, original, snapshot):
    version = uid()
    connection.execute(
        document_versions.insert().values(
            id=version,
            document_id=ident,
            status="queued",
            content_hash=checksum,
            parser=parser,
            payload={"original_path": str(original)},
        )
    )
    connection.execute(
        jobs.insert().values(
            queue="ingest",
            kind="ingest",
            payload={"document_id": ident, "document_version_id": version, "config_snapshot": snapshot},
        )
    )


def schedule_deletion(connection, ident, snapshot):
    connection.execute(
        documents.update()
        .where(documents.c.id == ident)
        .values(
            status="deleting",
            deleted_at=now(),
            updated_at=now(),
        )
    )
    connection.execute(
        jobs.insert().values(
            queue="ingest",
            kind="cleanup",
            payload={"document_id": ident, "config_snapshot": snapshot},
        )
    )


def mark_deleted(connection, ident):
    connection.execute(
        documents.update()
        .where(documents.c.id == ident)
        .values(
            status="deleted",
            updated_at=now(),
        )
    )


def set_stage(connection, doc, version_id, status):
    connection.execute(
        document_versions.update()
        .where(document_versions.c.id == version_id)
        .values(
            status=status,
            updated_at=now(),
        )
    )
    if doc["status"] != "ready":
        connection.execute(
            documents.update()
            .where(
                documents.c.id == doc["id"],
                documents.c.deleted_at.is_(None),
            )
            .values(status=status, updated_at=now())
        )


def publish_version(connection, doc, version, payload):
    connection.execute(
        document_versions.update()
        .where(document_versions.c.id == version["id"])
        .values(
            status="ready",
            updated_at=now(),
            payload={**version["payload"], **payload},
        )
    )
    connection.execute(
        documents.update()
        .where(documents.c.id == doc["id"])
        .values(
            status="ready",
            updated_at=now(),
        )
    )
