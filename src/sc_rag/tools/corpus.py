"""Lazy, snapshot-bound literal search over unmodified original PDF page text."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from collections import OrderedDict
from copy import deepcopy

import fitz
from sqlalchemy import select
from ..persistence import Database, documents, document_versions, index_versions


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _integer(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("Invalid pagination integer")
    return value


class CorpusTools:
    def __init__(self, settings, index_version_id, excluded_paper_ids=(), retriever=None):
        self.settings = settings
        self.index_version_id = index_version_id
        self.excluded = set(excluded_paper_ids)
        self.retriever = retriever
        self.deadline = None  # Absolute time.monotonic() deadline, set by the agent.
        self._scans = OrderedDict()
        self._scan_bytes = 0

    schemas = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }
        for name, description, properties, required in [
            (
                "search_papers",
                "Rank papers by semantic or keyword relevance. Only a preview, never a count.",
                {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
                ["query"],
            ),
            (
                "search_fulltext",
                "Count literal raw PDF occurrences, including references. Paginate all matches; inspect complete and errors.",
                {
                    "term": {"type": "string"},
                    "paper_ids": {"type": "array", "items": {"type": "string"}},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1},
                },
                ["term"],
            ),
            (
                "read_passages",
                "Read original PDF text. Page is 1-based; start and length are character offsets.",
                {
                    "paper_id": {"type": "string"},
                    "page": {"type": "integer", "minimum": 1},
                    "start": {"type": "integer", "minimum": 0},
                    "length": {"type": "integer", "minimum": 1},
                },
                ["paper_id", "page"],
            ),
        ]
    ]

    def execute(self, name, args):
        if name not in {"search_papers", "search_fulltext", "read_passages"}:
            raise ValueError("Unknown corpus tool")
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be an object")
        return getattr(self, name)(**args)

    def _catalog(self):
        db = Database(self.settings.database_path)
        try:
            with db.engine.connect() as c:
                snapshot = (
                    c.execute(select(index_versions).where(index_versions.c.id == self.index_version_id))
                    .mappings()
                    .one()
                )
                chunks = Path(snapshot["payload"]["chunks_path"])
                if not chunks.resolve().is_relative_to(Path(self.settings.data_dir).resolve()):
                    raise ValueError("Snapshot path outside managed storage")
                catalog = {}
                for line in chunks.read_text().split("\n"):
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    pid = chunk["paper_id"]
                    if pid not in self.excluded:
                        catalog.setdefault(pid, {k: chunk.get(k, "") for k in ("paper_id", "alias", "title")})
                rows = c.execute(select(document_versions, documents.c.paper_id).join(documents)).mappings()
                candidates = {}
                for row in rows:
                    published = row["payload"].get("index_version_id")
                    if row["status"] != "ready" or (
                        published != self.index_version_id and row["created_at"] > snapshot["created_at"]
                    ):
                        continue
                    # Publication time, not a queued version's creation time, governs eligibility.
                    if published and published != self.index_version_id:
                        pub = c.execute(
                            select(index_versions.c.created_at).where(index_versions.c.id == published)
                        ).scalar()
                        if pub is None or pub > snapshot["created_at"]:
                            continue
                    key = (published == self.index_version_id, row["created_at"], row["id"])
                    pid = row["paper_id"]
                    if pid not in candidates or key > candidates[pid][0]:
                        candidates[pid] = (key, dict(row))
                return catalog, {pid: item[1] for pid, item in candidates.items()}
        finally:
            db.engine.dispose()

    def _expired(self):
        return self.deadline is not None and time.monotonic() >= self.deadline

    def _pages(self, version):
        if self._expired():
            return [], ["deadline"]
        if not version or not version["payload"].get("original_path"):
            return [], ["missing_original"]
        path = Path(version["payload"]["original_path"]).resolve()
        if not path.is_relative_to(Path(self.settings.data_dir).resolve()):
            return [], ["unmanaged_original"]
        try:
            raw = path.read_bytes()
        except OSError:
            raw = None
        digest = _digest(raw) if raw is not None else version["content_hash"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return [], ["missing_original"]
        if digest != version["content_hash"]:
            return [], ["source_checksum_mismatch"]
        if self._expired():
            return [], ["deadline"]
        cache = Path(self.settings.data_dir) / "raw_pages" / (digest + ".json")
        try:
            cached = json.loads(cache.read_text())
            body = cached["body"]
            if (
                cached["checksum"] == _digest(json.dumps(body, ensure_ascii=False, sort_keys=True).encode())
                and body["source"] == digest
                and body["format"] == 1
            ):
                if self._expired():
                    return [], ["deadline"]
                return body["pages"], body["errors"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if raw is None:
            return [], ["missing_original"]
        pages, errors = [], []
        try:
            with fitz.open(stream=raw, filetype="pdf") as pdf:
                if pdf.needs_pass or len(pdf) == 0:
                    errors.append("unreadable_pdf")
                for page in pdf:
                    if self._expired():
                        errors.append("deadline")
                        break
                    try:
                        text = page.get_text("text", sort=False)
                        pages.append(text)
                        if not text.strip():
                            errors.append("empty_or_scanned_page:" + str(page.number + 1))
                    except Exception:
                        pages.append("")
                        errors.append("page_extraction_failed:" + str(page.number + 1))
        except Exception:
            errors.append("pdf_extraction_failed")
        if self._expired() and "deadline" not in errors:
            errors.append("deadline")
        if "deadline" in errors:
            return pages, errors  # Never persist deadline-truncated pages.
        body = {"source": digest, "format": 1, "pages": pages, "errors": errors}
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=cache.parent, delete=False) as stream:
                temporary = stream.name
                json.dump(
                    {
                        "body": body,
                        "checksum": _digest(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()),
                    },
                    stream,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, cache)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        return pages, errors

    def _base(self, count, errors):
        failed = len({e["paper_id"] for e in errors})
        return {
            "index_version_id": self.index_version_id,
            "complete": not errors,
            "incomplete": bool(errors),
            "coverage": {
                "document_total": count,
                "documents_complete": max(0, count - failed),
                "documents_failed": failed,
            },
            "errors": errors,
        }

    def source_headers(self):
        """Resolve names only from the pinned, visible index. No PDF scan needed."""
        index = getattr(self.retriever, "bm25", self.retriever)
        docs = {}
        for chunk in getattr(index, "chunks", ()):
            if chunk.paper_id in self.excluded or chunk.paper_id in docs:
                continue
            docs[chunk.paper_id] = dict(
                paper_id=chunk.paper_id, alias=chunk.alias, title=chunk.title, header=chunk.text[:360]
            )
        return docs

    def source_pages(self, paper_ids):
        """Read the exact document versions used by the full-text tools."""
        catalog, versions = self._catalog()
        result = {}
        for pid in paper_ids:
            if pid in catalog:
                pages, errors = self._pages(versions.get(pid))
                if not errors:
                    result[pid] = pages
        return result

    def search_papers(self, query, limit=10):
        _integer(limit, 1)
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        catalog, _ = self._catalog()
        papers, errors = [], []
        if self.retriever is not None and not self._expired():
            seen = set()
            response = self.retriever.search(query, limit=max(limit * 10, 100))
            for hit in getattr(response, "hits", response):
                if self._expired():
                    break
                data = hit if isinstance(hit, dict) else hit.model_dump(mode="json")
                pid = data.get("paper_id")
                if pid in catalog and pid not in seen:
                    seen.add(pid)
                    papers.append({**data, **catalog[pid]})
        elif self.retriever is None:
            for p in catalog.values():
                if self._expired():
                    break
                if query.casefold() in " ".join(p.values()).casefold():
                    papers.append(p)
        if self._expired():
            errors = [{"paper_id": pid, "code": "deadline"} for pid in catalog]
            if not errors:
                errors = [{"paper_id": None, "code": "deadline"}]
        return {
            **self._base(len(catalog), errors),
            "papers": papers[:limit],
            "hits": papers[:limit],
            "document_total": len(papers),
            "retrieval_ranked": self.retriever is not None,
        }

    def search_fulltext(self, term, paper_ids=None, offset=0, limit=50):
        _integer(offset)
        _integer(limit, 1)
        if not isinstance(term, str) or not term.strip():
            raise ValueError("term must be a nonempty literal string")
        if paper_ids is not None and (
            not isinstance(paper_ids, (list, tuple)) or any(not isinstance(p, str) for p in paper_ids)
        ):
            raise ValueError("paper_ids must be a list of IDs")
        key = (term, None if paper_ids is None else tuple(dict.fromkeys(paper_ids)))
        if key in self._scans:
            result, _ = self._scans[key]
            self._scans.move_to_end(key)
            return self._paginate(result, offset, limit)
        catalog, versions = self._catalog()
        selected = list(catalog) if paper_ids is None else list(dict.fromkeys(paper_ids))
        matches, errors, matched = [], [], set()
        needle, _ = self._normalized(term)
        if not needle:
            raise ValueError("Empty normalized term")
        for document_index, pid in enumerate(selected):
            if self._expired():
                errors.extend(
                    {"paper_id": pending, "code": "deadline"} for pending in selected[document_index:]
                )
                break
            if pid not in catalog:
                errors.append({"paper_id": pid, "code": "paper_not_in_snapshot"})
                continue
            pages, issues = self._pages(versions.get(pid))
            errors.extend({"paper_id": pid, "code": e} for e in issues)
            for page, text in enumerate(pages, 1):
                if self._expired():
                    errors.append({"paper_id": pid, "code": "deadline"})
                    break
                normalized, positions = self._normalized(text)
                cursor = 0
                while True:
                    if self._expired():
                        errors.append({"paper_id": pid, "code": "deadline"})
                        break
                    found = normalized.find(needle, cursor)
                    if found < 0:
                        break
                    a, b = positions[found], positions[found + len(needle) - 1] + 1
                    start, end = max(0, a - 200), min(len(text), b + 200)
                    matches.append(
                        {
                            **catalog[pid],
                            "page": page,
                            "start": start,
                            "end": end,
                            "match_start": a,
                            "match_end": b,
                            "text": text[start:end],
                        }
                    )
                    matched.add(pid)
                    cursor = found + len(needle)
        result = {
            **self._base(len(selected), errors),
            "matches": matches,
            "occurrence_total": len(matches),
            "document_total": len(matched),
        }
        if result["complete"]:
            size = len(json.dumps(result, ensure_ascii=False).encode())
            # LRU bounded by both entry count and serialized bytes.
            if size <= 8 * 1024 * 1024:
                while self._scans and (len(self._scans) >= 4 or self._scan_bytes + size > 8 * 1024 * 1024):
                    _, (_, removed) = self._scans.popitem(last=False)
                    self._scan_bytes -= removed
                self._scans[key] = (result, size)
                self._scan_bytes += size
        return self._paginate(result, offset, limit)

    @staticmethod
    def _paginate(result, offset, limit):
        return {
            **deepcopy({k: v for k, v in result.items() if k != "matches"}),
            "matches": deepcopy(result["matches"][offset : offset + limit]),
            "offset": offset,
            "limit": limit,
            "next_offset": offset + limit if offset + limit < result["occurrence_total"] else None,
        }

    @staticmethod
    def _normalized(text):
        # Fixed normalization only: user input is never a regular expression.
        skips = set()
        for match in re.finditer(r"[-\u00ad][ \t]*\r?\n[ \t]*", text):
            skips.update(range(match.start(), match.end()))
        chars, positions = [], []
        for i, char in enumerate(text):
            if i in skips:
                continue
            folded = " " if char.isspace() else char.casefold()
            if folded == " " and chars and chars[-1] == " ":
                continue
            chars.extend(folded)
            positions.extend([i] * len(folded))
        return "".join(chars), positions

    def citation_locations(self, paper_id, number, reference_page):
        """Candidate in-text bracket citations, including lists like [23, 7, 31]."""
        catalog, versions = self._catalog()
        if paper_id not in catalog or not re.fullmatch(r"\d{1,4}", number):
            return []
        pages, errors = self._pages(versions.get(paper_id))
        if errors:
            return []
        locations = []
        for page, text in enumerate(pages[:reference_page], 1):
            if self._expired():
                break
            for match in re.finditer(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]", text):
                if number not in re.findall(r"\d+", match[0]):
                    continue
                # Do not return the bibliography item as a citation to itself.
                if not text[text.rfind("\n", 0, match.start()) + 1 : match.start()].strip():
                    continue
                locations.append((page, match.start()))
                if len(locations) == 3:
                    return locations
        return locations

    def read_passages(self, paper_id, page, start=0, length=4000):
        _integer(page, 1)
        _integer(start)
        _integer(length, 1)
        catalog, versions = self._catalog()
        if paper_id not in catalog:
            return self._base(1, [{"paper_id": paper_id, "code": "paper_not_in_snapshot"}])
        pages, issues = self._pages(versions.get(paper_id))
        if page > len(pages):
            issues.append("page_out_of_range")
        text = pages[page - 1] if page <= len(pages) else ""
        end = min(len(text), start + length)
        return {
            **self._base(1, [{"paper_id": paper_id, "code": e} for e in issues]),
            **catalog[paper_id],
            "page": page,
            "start": start,
            "end": end,
            "text": text[start:end],
            "page_length": len(text),
            "next_start": end if end < len(text) else None,
        }


def cache_original(settings, version_record):
    """Warm original-page cache before publication without altering ingest parsing.

    Accepts a document_versions mapping; reports extraction failures as metadata.
    Does not access the database or require an index snapshot.
    """
    try:
        pages, errors = CorpusTools(settings, None)._pages(version_record)
    except Exception:
        return {"complete": False, "incomplete": True, "errors": ["raw_cache_failed"], "page_total": 0}
    return {"complete": not errors, "incomplete": bool(errors), "errors": errors, "page_total": len(pages)}
