"""Validate model tool calls and turn successful excerpts into source-bound evidence."""

import hashlib
import json
import re

from ..models import SearchHit
from .state import ToolRun


def source_failed(result, row):
    """Reject failed sources/pages, retaining unaffected excerpts in partial scans."""
    if result.get("error"):
        return True
    for error in result.get("errors") or []:
        if not isinstance(error, dict) or not error.get("paper_id"):
            return True  # Unscoped failures cannot establish excerpt provenance.
        if error["paper_id"] != row.get("paper_id"):
            continue
        page = error.get("page")
        if page is None:
            match = re.search(r":(\d+)$", str(error.get("code", "")))
            page = int(match.group(1)) if match else None
        if page is None or page == row.get("page"):
            return True
    return False


def extract_hits(result):
    rows = result.get("matches", result.get("passages", result.get("hits", result.get("papers", []))))
    if not rows and result.get("paper_id") and (result.get("text") or result.get("excerpt")):
        rows = [result]
    for row in rows:
        if not isinstance(row, dict) or source_failed(result, row):
            continue
        text = row.get("text") or row.get("excerpt")
        paper_id = row.get("paper_id")
        page = row.get("page")
        if (
            not isinstance(text, str)
            or not text
            or not isinstance(paper_id, str)
            or not re.fullmatch(r"[\w.-]+", paper_id)
            or not isinstance(page, int)
            or page < 1
        ):
            continue
        digest = hashlib.sha256(f"{paper_id}:{page}:{text}".encode()).hexdigest()[:20]
        yield SearchHit(
            chunk_id="tool_" + digest,
            paper_id=paper_id,
            page=page,
            text=text,
            alias=row.get("alias") or paper_id,
            title=row.get("title") or paper_id,
            score=1,
            rank=1,
        )


class ToolExecutor:
    def __init__(self, run: ToolRun, schemas: list[dict]):
        self.run = run
        self.allowed = {schema["function"]["name"] for schema in schemas}
        self.seen: set[str] = set()
        self.hits: dict[str, SearchHit] = {}
        self.calls = 0

    def _invoke(self, name: str, arguments: str) -> dict:
        args = json.loads(arguments)
        if not isinstance(args, dict) or name not in self.allowed:
            raise ValueError()
        key = name + json.dumps(args, sort_keys=True)
        if key in self.seen:
            return {"error": "repeated_call"}
        self.seen.add(key)
        self.run.step(name, "started")
        result = self.run.tools.execute(name, args)
        if not isinstance(result, dict):
            raise ValueError()
        return result

    def execute(self, call: dict, messages: list[dict]) -> bool:
        """Append the tool observation and report whether an explicit read added a page."""
        self.calls += 1
        name = call["function"]["name"]
        read_page = False
        try:
            result = self._invoke(name, call["function"]["arguments"])
            if not result.get("error"):
                for hit in extract_hits(result):
                    if (
                        sum(len(item.text) for item in self.hits.values()) + len(hit.text)
                        > self.run.max_context_chars
                    ):
                        continue
                    if name == "read_passages" and hit.chunk_id not in self.hits:
                        read_page = True
                        self.hits = {hit.chunk_id: hit, **self.hits}
                    else:
                        self.hits[hit.chunk_id] = hit
        except Exception:
            result = {"error": "invalid_arguments_or_tool_failure"}

        status = "succeeded"
        if result.get("error"):
            status = "failed"
        elif result.get("errors") or result.get("complete") is False:
            status = "partial"
        self.run.step(name, status)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False)[:16000],
            }
        )
        return read_page
