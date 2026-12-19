"""Post-hoc WeKnora output allowance diagnostic. Keep primary trials immutable."""

from platform_b import store, query, login, call, closing
from blind import load, normalize, dump, DATA, OUT
from pathlib import Path
import json, time, random, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

DIAG = OUT / "supplement"


def run(job):
    t, q = job
    dst = DIAG / str(t) / (q["id"] + ".json")
    if dst.exists():
        return
    ts = time.monotonic()
    record = dict(trial=t, arm="B8192", start=time.time(), **q)
    try:
        record.update(query(c, q["question"], info))
    except Exception as exc:
        record.update(status="error", error=type(exc).__name__, answer="")
    record.update(seconds=round(time.monotonic() - ts, 3), chat_usage=None)
    dump(dst, record)


def budget(c, agent, value):
    cfg = dict(agent["config"], max_completion_tokens=value)
    saved = call(
        c, "PUT", path, json=dict(name=agent["name"], description=agent["description"], config=cfg)
    )["data"]["config"]
    assert saved["max_completion_tokens"] == value
    assert {k: v for k, v in cfg.items() if k != "max_completion_tokens"} == {
        k: v for k, v in saved.items() if k != "max_completion_tokens"
    }
    print("budget", value, flush=True)


if __name__ == "__main__":
    path = "agents/builtin-quick-answer"
    info = store()
    jobs = []
    rng = random.Random(612141)
    qs = [json.loads(x) for x in (DATA / "questions.jsonl").read_text().splitlines()]
    for t in range(1, 4):
        rng.shuffle(qs)
        for q in qs:
            arms = list("ABCD")
            rng.shuffle(arms)
            jobs.append((t, q))
    with closing(login()) as c:
        agent = call(c, "GET", path)["data"]
        assert agent["config"]["max_completion_tokens"] == 0
        try:
            budget(c, agent, 8192)
            with ThreadPoolExecutor(max_workers=10) as pool:
                for i, f in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
                    f.result()
                    if i % 10 == 0:
                        print(i, flush=True)
        finally:
            budget(c, agent, 0)
