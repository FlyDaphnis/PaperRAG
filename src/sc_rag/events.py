from __future__ import annotations

import asyncio
import http.client
import json
import queue
import threading
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable, Iterable, Iterator

from .models import AgentStep, AnswerResponse


async def answer_events(work: Callable, *, stream_text=False) -> AsyncIterator[str]:
    pending: queue.Queue[tuple[str, dict]] = queue.Queue(maxsize=64)
    stopped = threading.Event()

    def publish(kind: str, data: dict) -> None:
        while not stopped.is_set():
            try:
                pending.put((kind, data), timeout=0.1)
                return
            except queue.Full:
                continue

    def run() -> None:
        try:
            emit_step = lambda step: publish("step", step.model_dump(mode="json"))
            if stream_text:
                response = work(emit_step, lambda text: publish("delta", {"text": text, "draft": True}))
            else:
                response = work(emit_step)
            publish("result", response.model_dump(mode="json"))
        except Exception:
            publish("error", {"message": "问答执行失败，请检查模型服务、配额及后端配置后重试。"})

    threading.Thread(target=run, daemon=True, name="answer-trace").start()
    try:
        while True:
            try:
                kind, data = await asyncio.to_thread(pending.get, True, 1)
            except queue.Empty:
                yield ": heartbeat\n\n"
                continue
            yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            if kind in {"result", "error"}:
                break
    finally:
        stopped.set()


def read_sse(lines: Iterable[bytes]) -> Iterator[tuple[str, dict]]:
    kind = "message"
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                payload = json.loads("\n".join(data))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid SSE event payload")
                yield kind, payload
            kind, data = "message", []
        elif line.startswith("event:"):
            kind = line[6:].lstrip(" ")
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))


def stream_answer(api_url: str, payload: dict) -> Iterator[tuple[str, dict]]:
    request = urllib.request.Request(
        f"{api_url.rstrip('/')}/answer/stream",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            for kind, data in read_sse(response):
                if kind == "error":
                    raise RuntimeError(data.get("message", "问答执行失败"))
                yield kind, data
                if kind == "result":
                    return
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"问答接口返回 HTTP {error.code}") from None
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        raise RuntimeError("无法连接问答服务，或连接已中断。") from None
    except (ValueError, UnicodeDecodeError):
        raise RuntimeError("问答事件格式错误，请重试。") from None
    raise RuntimeError("问答连接已中断，未收到最终答案，请重试。")
