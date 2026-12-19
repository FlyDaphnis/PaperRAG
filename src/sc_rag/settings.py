from __future__ import annotations

import os
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from dotenv import dotenv_values

SNAPSHOT_KEYS = frozenset(
    {
        "SC_RAG_EMBEDDING_PROVIDER",
        "SC_RAG_EMBEDDING_MODEL",
        "EMBED_MODEL_NAME",
        "SC_RAG_RERANK_PROVIDER",
        "SC_RAG_RERANK_K",
        "SC_RAG_RERANK_TIMEOUT",
        "RERANK_MODEL_NAME",
        "SC_RAG_LLM_MODEL",
        "OPENAI_MODEL_ID",
        "DEEPSEEK_MODEL_ID",
        "SC_RAG_LLM_TIMEOUT",
        "SC_RAG_LLM_RETRIES",
        "SC_RAG_LLM_BACKOFF_SECONDS",
        "SC_RAG_PARSER",
        "SC_RAG_PARSER_TIMEOUT",
        "SC_RAG_DOCREADER_ADDRESS",
        "SC_RAG_ANSWER_TIMEOUT",
        "SC_RAG_INGEST_TIMEOUT",
    }
)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    database_path: Path
    redis_url: str = field(repr=False)
    upload_limit_mib: int
    parser: str
    docreader_address: str
    parser_timeout: int
    answer_timeout: int
    ingest_timeout: int
    values: Mapping[str, str] = field(repr=False)

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Settings":
        selected = env_file or (
            Path(os.environ["SC_RAG_ENV_FILE"]) if os.environ.get("SC_RAG_ENV_FILE") else None
        )
        values = {}
        if selected is not None:
            if not selected.is_file():
                raise ValueError("Configured environment file does not exist")
            values.update(
                {
                    key: value
                    for key, value in dotenv_values(selected, interpolate=False).items()
                    if value is not None
                }
            )
        values.update(os.environ)
        if selected is not None:
            values["SC_RAG_ENV_FILE"] = str(selected.resolve())
        return cls.from_values(values)

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> "Settings":
        values = dict(values)

        for name in ("SC_RAG_MANAGED", "SC_RAG_LANGFUSE_ENABLED", "SC_RAG_LANGFUSE_CAPTURE_CONTENT"):
            if name in values and values[name].lower() not in ("true", "false"):
                raise ValueError(f"{name} must be true or false")
        ranges = {
            "SC_RAG_RERANK_K": (int, 1, 500),
            "SC_RAG_API_PORT": (int, 1, 65535),
            "SC_RAG_UI_PORT": (int, 1, 65535),
            "SC_RAG_LLM_RETRIES": (int, 0, None),
            "SC_RAG_LLM_BACKOFF_SECONDS": (float, 0, None),
            "SC_RAG_LLM_TIMEOUT": (float, 0.001, None),
            "SC_RAG_RERANK_TIMEOUT": (float, 0.001, None),
        }
        for name, (convert, minimum, maximum) in ranges.items():
            if name not in values:
                continue
            try:
                number = convert(values[name])
                if (
                    not math.isfinite(number)
                    or number < minimum
                    or (maximum is not None and number > maximum)
                ):
                    raise ValueError()
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{name} is outside its supported numeric range") from None

        def positive(name, default):
            try:
                value = int(values.get(name, default))
                if value <= 0:
                    raise ValueError()
                return value
            except (ValueError, TypeError):
                raise ValueError(f"{name} must be a positive integer") from None

        data_dir = Path(values.get("SC_RAG_DATA_DIR", "artifacts/managed")).expanduser().resolve()
        parser = values.get("SC_RAG_PARSER", "pymupdf")
        if parser not in ("pymupdf", "weknora"):
            raise ValueError("SC_RAG_PARSER must be pymupdf or weknora")
        redis_url = values.get("SC_RAG_REDIS_URL", "redis://127.0.0.1:6379/0")
        if not redis_url.startswith(("redis://", "rediss://", "unix://")):
            raise ValueError("Invalid Redis URL scheme")
        return cls(
            data_dir=data_dir,
            database_path=Path(values.get("SC_RAG_DATABASE_PATH", str(data_dir / "sc_rag.sqlite3")))
            .expanduser()
            .resolve(),
            redis_url=redis_url,
            upload_limit_mib=positive("SC_RAG_UPLOAD_LIMIT_MIB", 50),
            parser=parser,
            docreader_address=values.get("SC_RAG_DOCREADER_ADDRESS", "127.0.0.1:50051"),
            parser_timeout=positive("SC_RAG_PARSER_TIMEOUT", 120),
            answer_timeout=positive("SC_RAG_ANSWER_TIMEOUT", 300),
            ingest_timeout=positive("SC_RAG_INGEST_TIMEOUT", 1800),
            values=MappingProxyType(values),
        )

    def install_environment_defaults(self) -> None:
        for key, value in self.values.items():
            os.environ.setdefault(key, value)

    def public_snapshot(self) -> dict[str, str]:
        # Endpoints and credentials are resolved from deployment settings, never persisted.
        return {key: self.values.get(key, "") for key in SNAPSHOT_KEYS}

    def with_snapshot(self, snapshot: Mapping[str, str]) -> "Settings":
        values = dict(self.values)
        for key in SNAPSHOT_KEYS:
            if key in snapshot:
                if snapshot[key] == "":
                    values.pop(key, None)
                else:
                    values[key] = snapshot[key]
        return self.from_values(values)
