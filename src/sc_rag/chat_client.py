"""Chat client helpers for grounded answering."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol
import http.client

from .observability import record_usage, traced, update_current


class ChatStreamError(RuntimeError):
    """Stream failure with explicit metadata, excluded from the safe message."""

    def __init__(self, reason, partial_content="", *, finish_reason=None, usage=None):
        super().__init__(f"LLM stream failed: {reason}")
        self.reason = reason
        self.partial_content = partial_content
        self.finish_reason = finish_reason
        self.usage = usage


def _sse_data(response):
    # HTTPResponse buffers these reads; byte framing tolerates fragmented UTF-8.
    line, data, after_cr = bytearray(), [], False
    while True:
        byte = response.read(1)
        if not byte:
            return
        if after_cr and byte == b"\n":
            after_cr = False
            continue
        after_cr = byte == b"\r"
        if byte not in (b"\r", b"\n"):
            line.extend(byte)
            continue
        value = bytes(line)
        line.clear()
        if not value:
            if data:
                yield b"\n".join(data).decode("utf-8")
                data.clear()
        elif value.startswith(b"data:"):
            value = value[5:]
            data.append(value[1:] if value.startswith(b" ") else value)


class ChatClient(Protocol):
    model_name: str

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class OpenAICompatibleChatClient:
    """Minimal client for OpenAI-compatible `/chat/completions` APIs."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout: float = 90.0,
        *,
        retries: int | None = None,
        backoff: float | None = None,
    ) -> None:
        if not base_url or not api_key or not model_name:
            raise ValueError("LLM base URL, API key, and model name are required")
        self.base_url = base_url.strip().rstrip("/")
        self.api_key = api_key.strip()
        self.model_name = model_name.strip()
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff

    @classmethod
    def from_env(cls) -> "OpenAICompatibleChatClient":
        return cls.from_values(os.environ)

    @classmethod
    def from_values(cls, configuration) -> "OpenAICompatibleChatClient":
        definitions = (
            ("SC_RAG_LLM", ("SC_RAG_LLM_BASE_URL", "SC_RAG_LLM_API_KEY", "SC_RAG_LLM_MODEL")),
            ("OPENAI", ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL_ID")),
            ("DEEPSEEK", ("DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL_ID")),
        )
        incomplete: list[str] = []
        for label, names in definitions:
            values = tuple(configuration.get(name, "").strip() for name in names)
            present = [name for name, value in zip(names, values) if value]
            if len(present) == len(names):
                timeout = float(configuration.get("SC_RAG_LLM_TIMEOUT", "90"))
                return cls(
                    *values,
                    timeout=timeout,
                    retries=max(0, int(configuration.get("SC_RAG_LLM_RETRIES", "2"))),
                    backoff=max(0.0, float(configuration.get("SC_RAG_LLM_BACKOFF_SECONDS", "0.5"))),
                )
            if present:
                missing = [name for name, value in zip(names, values) if not value]
                incomplete.append(f"{label} missing {', '.join(missing)}")
        detail = "; ".join(incomplete) or "no supported variable group is set"
        raise ValueError(
            "LLM configuration requires one complete group of base URL, API key, and model name; " + detail
        )

    @traced("chat_completion", inputs=("system_prompt", "user_prompt"))
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            return self._post_with_retry({**payload, "response_format": {"type": "json_object"}})
        except urllib.error.HTTPError as error:
            if error.code != 400:
                self._raise_http_error(error)
        # Some OpenAI-compatible relays reject response_format. The prompt and
        # fail-closed parser still require one strict JSON object on this retry.
        try:
            return self._post_with_retry(payload)
        except urllib.error.HTTPError as error:
            self._raise_http_error(error)

    @traced("chat_completion_stream", kind="generation", inputs=("system_prompt", "user_prompt"), model=True)
    def complete_stream(self, system_prompt: str, user_prompt: str, on_delta: Callable[[str], None]) -> str:
        """Synchronously emit raw JSON content; return concatenated content.

        Failures raise ChatStreamError with reason, partial_content,
        finish_reason and usage. Callback exceptions propagate unchanged.
        Usage goes to record_usage. Never replay after a nonempty delta.
        """
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        retries = (
            self.retries if self.retries is not None else max(0, int(os.getenv("SC_RAG_LLM_RETRIES", "2")))
        )
        backoff = (
            self.backoff
            if self.backoff is not None
            else max(0.0, float(os.getenv("SC_RAG_LLM_BACKOFF_SECONDS", "0.5")))
        )
        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        for attempt in range(retries + 1):
            parts, usage, finish = [], None, None
            callback_failed, retryable, reason = False, False, "invalid_event"
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    done = False
                    for data in _sse_data(response):
                        if data.strip() == "[DONE]":
                            done = True
                            break
                        event = json.loads(data)
                        if not isinstance(event, dict):
                            raise ValueError()
                        if event.get("error"):
                            reason = "server_error"
                            raise ValueError()
                        if isinstance(event.get("usage"), dict):
                            usage = event["usage"]
                            record_usage(usage)
                        for choice in event.get("choices", []):
                            if choice.get("index", 0) != 0:
                                continue
                            content = choice.get("delta", {}).get("content")
                            if content is not None and not isinstance(content, str):
                                raise ValueError()
                            if content:
                                if finish is not None:
                                    raise ValueError()
                                parts.append(content)
                                try:
                                    on_delta(content)
                                except BaseException:
                                    callback_failed = True
                                    raise
                            if choice.get("finish_reason") is not None:
                                finish = choice["finish_reason"]
                                update_current(metadata={"finish_reason": finish})
                    if finish == "length":
                        reason = "length"
                    elif not done or finish is None:
                        reason, retryable = "truncated", True
                    elif finish != "stop":
                        reason = "unexpected_finish_reason"
                    else:
                        return "".join(parts)
            except urllib.error.HTTPError as error:
                if callback_failed:
                    raise
                reason = f"http_{error.code}"
                retryable = error.code in (408, 429) or error.code >= 500
                if error.code == 400 and "response_format" in payload:
                    payload.pop("response_format")
                    retryable = True
                error.close()
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                if callback_failed:
                    raise
                reason, retryable = "transport_error", True
            except (ValueError, TypeError, KeyError, AttributeError):
                if callback_failed:
                    raise
            if parts or not retryable or attempt >= retries:
                raise ChatStreamError(reason, "".join(parts), finish_reason=finish, usage=usage) from None
            time.sleep(backoff * (2**attempt))
        raise ChatStreamError("retry_exhausted")

    @traced("chat_tools", kind="generation", inputs=("messages", "tools"), model=True)
    def chat_tools(self, messages, tools, *, deadline=None) -> dict:
        """Return the assistant envelope, preserving tool call IDs and arguments.

        deadline is an absolute monotonic deadline shared by all attempts.
        """
        payload = {"model": self.model_name, "messages": messages, "tools": tools}
        retries = (
            self.retries if self.retries is not None else max(0, int(os.getenv("SC_RAG_LLM_RETRIES", "2")))
        )
        backoff = (
            self.backoff
            if self.backoff is not None
            else float(os.getenv("SC_RAG_LLM_BACKOFF_SECONDS", "0.5"))
        )
        deadline = deadline if deadline is not None else time.monotonic() + self.timeout * (retries + 1)
        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        for attempt in range(retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Tool planning deadline exhausted")
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode(),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=min(self.timeout, remaining)) as response:
                    body = json.loads(response.read().decode())
                if time.monotonic() >= deadline:
                    raise TimeoutError("Tool planning deadline exhausted")
                record_usage(body.get("usage"))
                message = body["choices"][0]["message"]
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    raise ValueError("Invalid assistant tool message")
                return message
            except urllib.error.HTTPError as error:
                if error.code not in (408, 429) and error.code < 500 or attempt >= retries:
                    self._raise_http_error(error)
                error.close()
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                if attempt >= retries:
                    raise RuntimeError("Could not reach the LLM tool API") from None
            delay = max(0, backoff) * 2**attempt
            if time.monotonic() + delay >= deadline:
                raise TimeoutError("Tool planning deadline exhausted")
            time.sleep(delay)
        raise RuntimeError("Tool planning retry budget exhausted")

    def _post_with_retry(self, payload: dict[str, object]) -> str:
        retries = (
            self.retries if self.retries is not None else max(0, int(os.getenv("SC_RAG_LLM_RETRIES", "2")))
        )
        backoff = (
            self.backoff
            if self.backoff is not None
            else max(0.0, float(os.getenv("SC_RAG_LLM_BACKOFF_SECONDS", "0.5")))
        )
        for attempt in range(retries + 1):
            try:
                return self._post(payload)
            except urllib.error.HTTPError as error:
                retryable = error.code == 408 or error.code == 429 or error.code >= 500
                if not retryable or attempt >= retries:
                    raise
                time.sleep(backoff * (2**attempt))
            except urllib.error.URLError:
                if attempt >= retries:
                    raise
                time.sleep(backoff * (2**attempt))
            except RuntimeError as error:
                if not str(error).startswith("Could not reach the LLM API:") or attempt >= retries:
                    raise
                time.sleep(backoff * (2**attempt))
        raise RuntimeError("LLM request exhausted retry budget")

    @traced("model_attempt", kind="generation", inputs=("payload",), model=True)
    def _post(self, payload: dict[str, object]) -> str:
        update_current(model_parameters={"temperature": payload.get("temperature")})
        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "sc-rag/0.1 (+https://github.com/sylviaedward/SC-RAG)",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError:
            raise
        except urllib.error.URLError as error:
            raise RuntimeError(f"Could not reach the LLM API: {error.reason}") from error
        record_usage(body.get("usage"))
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("LLM API response does not contain message content") from error

    def _raise_http_error(self, error: urllib.error.HTTPError) -> None:
        detail = error.read().decode("utf-8", errors="replace")[:500].strip()
        if not detail:
            detail = str(error.reason or "empty response body")
        raise RuntimeError(
            f"LLM API returned HTTP {error.code} for model {self.model_name!r}: {detail}"
        ) from error
