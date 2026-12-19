"""Local cross-encoder and DashScope rerankers."""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from typing import Protocol, Sequence
from urllib.parse import urlsplit

from ..observability import record_usage, traced

DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker(Protocol):
    model_name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError("Install Phase 1 dependencies with `make setup-hybrid`.") from error
        self.model_name = model_name
        import torch

        torch.set_num_threads(int(os.getenv("SC_RAG_TORCH_THREADS", "2")))
        self.model = CrossEncoder(model_name)

    @traced("rerank", kind="generation", inputs=("query", "passages"), model=True)
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        values = self.model.predict(
            [(query, passage) for passage in passages],
            batch_size=8,
            show_progress_bar=False,
        )
        return [float(value) for value in values]


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


class DashScopeReranker:
    def __init__(self, base_url: str, api_key: str, model_name: str, timeout: float = 30) -> None:
        endpoint = urlsplit(base_url.strip())
        if (
            endpoint.scheme != "https"
            or not endpoint.hostname
            or not endpoint.hostname.endswith(".aliyuncs.com")
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("Rerank requires an HTTPS Alibaba Cloud base URL without credentials")
        if not api_key.strip() or not model_name.strip():
            raise ValueError("Rerank API key and model name are required")
        if any(ord(character) < 33 or ord(character) > 126 for character in api_key.strip()):
            raise ValueError("Rerank API key contains invalid header characters")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Rerank timeout must be positive and finite")
        self.url = f"https://{endpoint.netloc}/api/v1/services/rerank/text-rerank/text-rerank"
        self.api_key = api_key.strip()
        self.model_name = model_name.strip()
        self.timeout = timeout
        self.opener = urllib.request.build_opener(NoRedirectHandler())

    @traced("rerank", kind="generation", inputs=("query", "passages"), model=True)
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        if len(passages) > 500:
            raise ValueError("Rerank supports at most 500 candidates per request")
        payload = {
            "model": self.model_name,
            "input": {"query": query, "documents": list(passages)},
            "parameters": {"top_n": len(passages), "return_documents": False},
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"Rerank API returned HTTP {error.code}; check model access, quota and configuration"
            ) from None
        except (urllib.error.URLError, TimeoutError):
            raise RuntimeError("Rerank API connection failed or timed out") from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Rerank API returned invalid JSON") from None
        except (ValueError, OSError):
            raise RuntimeError("Rerank API transport failed") from None
        record_usage(body.get("usage"))
        try:
            rows = body["output"]["results"]
            if not isinstance(rows, list) or len(rows) != len(passages):
                raise ValueError("Rerank response must score every candidate")
            scores: dict[int, float] = {}
            for row in rows:
                index, score = row["index"], row["relevance_score"]
                if type(index) is not int or index < 0 or index >= len(passages) or index in scores:
                    raise ValueError("Rerank returned invalid or duplicate candidate indexes")
                if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Rerank returned an invalid relevance score")
                scores[index] = float(score)
            return [scores[index] for index in range(len(passages))]
        except (KeyError, TypeError):
            raise ValueError("Rerank API returned an invalid response schema") from None


def configured_reranker(values=None) -> DashScopeReranker | None:
    values = os.environ if values is None else values
    provider = values.get("SC_RAG_RERANK_PROVIDER", "none").strip().lower()
    if provider == "none":
        return None
    if provider != "dashscope":
        raise ValueError("SC_RAG_RERANK_PROVIDER must be none or dashscope")
    embedding_base = values.get("EMBED_BASE_URL", "").strip()
    base = values.get("RERANK_BASE_URL", "").strip() or embedding_base
    key = values.get("RERANK_API_KEY", "").strip()
    if not key:
        if urlsplit(base).netloc != urlsplit(embedding_base).netloc:
            raise ValueError("A different rerank origin requires its own RERANK_API_KEY")
        key = values.get("EMBED_API_KEY", "")
    return DashScopeReranker(
        base,
        key,
        values.get("RERANK_MODEL_NAME", "").strip() or "qwen3-rerank",
        timeout=float(values.get("SC_RAG_RERANK_TIMEOUT", "30")),
    )
