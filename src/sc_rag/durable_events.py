from __future__ import annotations

import asyncio
import http.client
import json
import time
import urllib.error
import urllib.request


async def event_stream(database, run_id, after=0, redis_url=None):
    """Redis only wakes readers; every event, including replay, comes from SQLite."""
    client = subscriber = None
    if redis_url:
        try:
            from redis.asyncio import Redis

            client = Redis.from_url(redis_url, socket_connect_timeout=0.5, socket_timeout=1)
            subscriber = client.pubsub()
            await subscriber.subscribe(f"sc_rag:run:{run_id}")
        except Exception:
            if subscriber is not None:
                await subscriber.aclose()
            if client is not None:
                await client.aclose()
            client = subscriber = None
    try:
        async for frame in _stored_events(database, run_id, after, subscriber):
            yield frame
    finally:
        if subscriber is not None:
            await subscriber.aclose()
        if client is not None:
            await client.aclose()


async def _stored_events(database, run_id, after, subscriber):
    cursor = after
    last_heartbeat = time.monotonic()
    while True:
        rows = await asyncio.to_thread(database.list_events, run_id, after=cursor)
        for row in rows:
            cursor = row["seq"]
            yield f"id: {cursor}\nevent: {row['kind']}\ndata: {json.dumps(row['data'], ensure_ascii=False)}\n\n"
            if row["kind"] in ("result", "error"):
                return
        state = await asyncio.to_thread(database.get_run, run_id)
        if state is None:
            return
        if state["status"] in ("succeeded", "failed", "interrupted", "cancelled"):
            remaining = await asyncio.to_thread(database.list_events, run_id, after=cursor)
            if not remaining:
                return
            continue
        if time.monotonic() - last_heartbeat >= 10:
            yield ": heartbeat\n\n"
            last_heartbeat = time.monotonic()
        if subscriber is not None:
            try:
                await subscriber.get_message(ignore_subscribe_messages=True, timeout=0.25)
                continue
            except Exception:
                subscriber = None
        await asyncio.sleep(0.25)


def parse_frames(lines):
    identifier, kind, data = "", "message", []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                payload = json.loads("\n".join(data))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid event payload")
                yield identifier, kind, payload
            identifier, kind, data = "", "message", []
        elif line.startswith("id:"):
            identifier = line[3:].strip()
        elif line.startswith("event:"):
            kind = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))


def stream_run(api_url, run_id, after=0, retries=5):
    cursor = after
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            f"{api_url}/runs/{run_id}/events",
            headers={"Accept": "text/event-stream", "Last-Event-ID": str(cursor)},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                for identifier, kind, payload in parse_frames(response):
                    sequence = int(identifier)
                    if sequence <= cursor:
                        continue
                    cursor = sequence
                    yield cursor, kind, payload
                    if kind in ("result", "error"):
                        return
        except urllib.error.HTTPError as error:
            if error.code < 500:
                raise RuntimeError(f"事件订阅失败 HTTP {error.code}") from None
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            pass
        if attempt < retries:
            time.sleep(min(0.5 * 2**attempt, 5))
    raise RuntimeError("暂时无法恢复连接；任务仍保留，可从历史会话继续查看。")
