from __future__ import annotations

import inspect
import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from enum import Enum
from functools import wraps

logger = logging.getLogger(__name__)
_client = None
_initialized = False
_provider = None
_lock = threading.Lock()
_active = ContextVar("sc_rag_observation", default=None)
_execution = ContextVar("sc_rag_execution", default=None)
_blocked_keys = {"authorization", "headers", "api_key", "secret_key", "password", "vector", "embedding"}


def enabled() -> bool:
    return os.getenv("SC_RAG_LANGFUSE_ENABLED", "false").lower() == "true"


def _get_client():
    global _client, _initialized, _provider
    with _lock:
        if _initialized:
            return _client
        _initialized = True
        try:
            from langfuse import Langfuse
            from opentelemetry.sdk.trace import TracerProvider
            from urllib.parse import urlsplit

            public = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
            secret = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
            base = os.getenv("LANGFUSE_BASE_URL", "").strip()
            endpoint = urlsplit(base)
            if not public or not secret or endpoint.scheme != "https" or not endpoint.hostname:
                raise ValueError("Missing Cloud configuration")
            if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
                raise ValueError("Invalid Cloud URL")
            _provider = TracerProvider(shutdown_on_exit=False)
            _client = Langfuse(
                public_key=public,
                secret_key=secret,
                base_url=base,
                timeout=3,
                flush_interval=2,
                tracer_provider=_provider,
                mask=lambda data, **kwargs: _clean(data),
            )
        except Exception:
            logger.warning("Langfuse initialization unavailable; answering remains enabled")
        return _client


def _clean(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    elif is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, Enum):
        return _clean(value.value)
    if isinstance(value, dict):
        return {
            str(key): _clean(item)
            for key, item in value.items()
            if str(key).lower() not in _blocked_keys
            and not str(key).lower().endswith(("_key", "_secret", "_password"))
        }
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, str):
        for name, secret in os.environ.items():
            if (
                secret
                and len(secret) >= 4
                and any(
                    marker in name.upper() for marker in ("API_KEY", "SECRET", "PASSWORD", "ACCESS_TOKEN")
                )
            ):
                value = value.replace(secret, "[REDACTED]")
        return value
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return type(value).__name__


def _fields(values):
    capture = os.getenv("SC_RAG_LANGFUSE_CAPTURE_CONTENT", "false").lower() == "true"
    return {
        key: _clean(value)
        for key, value in values.items()
        if value is not None and (capture or key not in ("input", "output"))
    }


class Observation:
    def __init__(self, handle=None):
        self.handle = handle

    def update(self, **fields):
        if self.handle is not None:
            try:
                self.handle.update(**_fields(fields))
            except Exception:
                pass


@contextmanager
def execution_context(**identifiers):
    """Carry non-secret business identifiers through nested observations."""
    token = _execution.set({**(_execution.get() or {}), **identifiers})
    try:
        yield
    finally:
        _execution.reset(token)


@contextmanager
def observation(name, *, kind="span", input=None, metadata=None, model=None):
    manager = None
    span = Observation()
    if enabled():
        try:
            client = _get_client()
            if client is not None:
                identifiers = _execution.get()
                if identifiers:
                    metadata = {**identifiers, **(metadata or {})}
                candidate = client.start_as_current_observation(
                    name=name, as_type=kind, **_fields({"input": input, "metadata": metadata, "model": model})
                )
                span = Observation(candidate.__enter__())
                manager = candidate
                if identifiers and identifiers.get("session_id"):
                    try:
                        span.handle.update_trace(session_id=identifiers["session_id"])
                    except Exception:
                        pass
        except Exception:
            pass
    token = _active.set(span)
    try:
        yield span
    except BaseException as error:
        span.update(level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        _active.reset(token)
        if manager is not None:
            try:
                manager.__exit__(None, None, None)
            except Exception:
                pass


def update_current(**fields):
    span = _active.get()
    if span is not None:
        span.update(**fields)


def record_usage(usage):
    if not isinstance(usage, dict):
        return
    details = {}
    for source, target in (
        ("prompt_tokens", "input"),
        ("input_tokens", "input"),
        ("completion_tokens", "output"),
        ("output_tokens", "output"),
        ("total_tokens", "total"),
    ):
        count = usage.get(source)
        if type(count) is int and count >= 0:
            details[target] = count
    if details:
        update_current(usage_details=details)


def traced(name, *, kind="span", inputs=(), output=True, model=False):
    def decorate(function):
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            if not enabled():
                return function(*args, **kwargs)
            captured = {}
            model_name = None
            try:
                arguments = signature.bind(*args, **kwargs).arguments
                captured = {key: arguments[key] for key in inputs if key in arguments}
                if model:
                    model_name = getattr(arguments.get("self"), "model_name", None)
            except Exception:
                pass
            with observation(name, kind=kind, input=captured, model=model_name) as span:
                result = function(*args, **kwargs)
                try:
                    metadata = {}
                    for key in (
                        "status",
                        "mode",
                        "retrieved_chunks",
                        "candidate_chunks",
                        "generation_attempts",
                    ):
                        value = getattr(result, key, None)
                        if isinstance(value, (str, int, Enum)):
                            metadata[key] = value
                    if hasattr(result, "hits"):
                        metadata["hit_count"] = len(result.hits)
                    elif isinstance(result, list):
                        metadata["count"] = len(result)
                    if metadata:
                        span.update(metadata=metadata)
                except Exception:
                    pass
                if output:
                    span.update(output=result)
                return result

        return wrapped

    return decorate


def shutdown_observability(timeout=4):
    client = _client
    if client is None:
        return

    def flush():
        try:
            client.shutdown()
            if _provider is not None:
                _provider.shutdown()
        except Exception:
            pass

    worker = threading.Thread(target=flush, daemon=True, name="langfuse-flush")
    worker.start()
    worker.join(timeout=max(0, timeout))
