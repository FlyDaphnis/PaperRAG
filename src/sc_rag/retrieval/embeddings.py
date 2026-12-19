"""Local and API embedding providers and the shared passage representation."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol, Sequence

import numpy as np

from ..models import Chunk
from ..observability import observation, record_usage, traced

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


class Embedder(Protocol):
    model_name: str

    def encode(self, texts: Sequence[str], *, show_progress: bool = False) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Install Phase 1 dependencies with `make setup-hybrid`.") from error
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    @traced("embedding", kind="embedding", inputs=("texts",), output=False, model=True)
    def encode(self, texts: Sequence[str], *, show_progress: bool = False) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(vectors, dtype=np.float32)


class OpenAICompatibleEmbedder:
    """Embedding client for an OpenAI-compatible `/embeddings` endpoint."""

    def __init__(self, base_url: str, api_key: str, model_name: str, batch_size: int = 32) -> None:
        if not base_url or not api_key or not model_name:
            raise ValueError("Embedding base URL, API key, and model name are required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.batch_size = batch_size

    @classmethod
    def from_env(cls) -> "OpenAICompatibleEmbedder":
        return cls(
            base_url=os.getenv("EMBED_BASE_URL", ""),
            api_key=os.getenv("EMBED_API_KEY", ""),
            model_name=os.getenv("EMBED_MODEL_NAME", ""),
        )

    def encode(self, texts: Sequence[str], *, show_progress: bool = False) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            payload = json.dumps({"model": self.model_name, "input": batch}).encode("utf-8")
            request = urllib.request.Request(
                f"{self.base_url}/embeddings",
                data=payload,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with observation(
                "embedding",
                kind="embedding",
                input=batch,
                model=self.model_name,
                metadata={"batch_size": len(batch)},
            ) as span:
                try:
                    with urllib.request.urlopen(request, timeout=90) as response:
                        body = json.loads(response.read().decode("utf-8"))
                except urllib.error.HTTPError as error:
                    detail = error.read().decode("utf-8", errors="replace")[:500]
                    raise RuntimeError(f"Embedding API returned HTTP {error.code}: {detail}") from error
                except urllib.error.URLError as error:
                    raise RuntimeError(f"Could not reach the embedding API: {error.reason}") from error
                ordered = sorted(body["data"], key=lambda item: item["index"])
                if len(ordered) != len(batch):
                    raise ValueError("Embedding API response count does not match request count")
                vectors.extend(item["embedding"] for item in ordered)
                record_usage(body.get("usage"))
                span.update(
                    metadata={
                        "batch_size": len(batch),
                        "dimensions": len(ordered[0]["embedding"]) if ordered else 0,
                    }
                )
            if show_progress:
                print(f"embedded {min(start + len(batch), len(texts))}/{len(texts)}")
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embedding API returned a zero vector")
        return matrix / norms


def create_embedder(provider: str, model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embedder:
    if provider == "local":
        return SentenceTransformerEmbedder(model_name)
    if provider == "api":
        return OpenAICompatibleEmbedder.from_env()
    raise ValueError(f"Unknown embedding provider: {provider}")


def passage_text(chunk: Chunk) -> str:
    return f"passage: {chunk.title}. {chunk.retrieval_text()}"
