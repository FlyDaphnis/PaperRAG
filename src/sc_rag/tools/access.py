"""Shared snapshot and visibility checks for HTTP and local MCP reads."""

import time

from sqlalchemy import select

from ..persistence import documents


class CorpusRequestError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def run_corpus_request(
    database, settings, index_version_id, operation, *, term, paper_ids, search_token=None, active_only=False
):
    """Serialize artifact reads with lifecycle deletion and snapshot GC."""
    from pathlib import Path
    from .corpus import CorpusTools
    from ..persistence import index_versions, settings as pointers
    from ..ingestion.publication import CorpusService

    deadline = time.monotonic() + 60
    with CorpusService(database, settings).publication_lock():
        with database.engine.connect() as connection:
            active = connection.execute(
                select(pointers.c.value).where(pointers.c.key == "active_index_version")
            ).scalar()
            if active_only and index_version_id and index_version_id != active:
                raise CorpusRequestError(409, "Corpus changed; restart search")
            version = index_version_id or active
            if not version:
                raise CorpusRequestError(409, "No published corpus")
            row = (
                connection.execute(select(index_versions).where(index_versions.c.id == version))
                .mappings()
                .first()
            )
            if not row:
                raise CorpusRequestError(404, "Unknown index version")
            if row["status"] in ("retired", "cleanup_pending") or row["payload"].get("artifacts_deleted"):
                raise CorpusRequestError(410, "Index expired; restart search")
            for key in ("chunks_path", "parents_path"):
                path = row["payload"].get(key)
                if path and not Path(path).resolve().is_relative_to(
                    (settings.data_dir / "indexes").resolve()
                ):
                    raise CorpusRequestError(409, "Unsafe corpus artifact path")
            excluded = set(
                connection.execute(
                    select(documents.c.paper_id).where(documents.c.deleted_at.is_not(None))
                ).scalars()
            )
        import hashlib
        import json

        fingerprint = {
            "index_version_id": version,
            "term": CorpusTools._normalized(term)[0],
            "paper_ids": sorted(set(paper_ids)) if paper_ids is not None else None,
            "excluded_paper_ids": sorted(excluded),
        }
        token = hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if search_token is not None and search_token != token:
            raise CorpusRequestError(409, "Search visibility or query changed; restart search")
        try:
            tool = CorpusTools(settings, version, excluded_paper_ids=excluded)
            tool.deadline = deadline
            result = operation(tool)
        except FileNotFoundError:
            raise CorpusRequestError(410, "Corpus artifacts unavailable; restart search") from None
        except ValueError as error:
            raise CorpusRequestError(422, "Invalid corpus request") from None
        return {**result, "index_version_id": version, "search_token": token}
