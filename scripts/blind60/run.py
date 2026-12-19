"""No gold file or scoring module in this process. Each task gets a fresh history."""

import os

os.environ["SC_RAG_LANGFUSE_ENABLED"] = "false"
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
import time, json, threading, hashlib, random, copy
import files_a, platform_b
from corpus import corpus, DATA, OUT
from sc_rag import chat_client
from sc_rag.tools.corpus import CorpusTools
from sc_rag.models import AnswerMode
from sc_rag.settings import Settings
from sc_rag.services.runtime import build_answer_service, close_answer_service
from sc_rag.persistence import Database
from sc_rag.prompt_settings import PromptStore
from sc_rag.chat_client import OpenAICompatibleChatClient

pool = threading.local()


def usage(u):
    if isinstance(u, dict) and hasattr(pool, "usage"):
        pool.usage.append({k: v for k, v in u.items() if isinstance(v, (int, float))})


def execute(item):
    arm, trial, q = item
    folder = OUT / "raw" / str(trial) / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (q["id"] + ".json")
    if path.exists():
        return
    pool.usage = []
    t = time.monotonic()
    record = dict(arm=arm, trial=trial, **q, start=time.time(), index=version, model=client.model_name)
    try:
        if arm == "A":
            resp = files_a.direct(client, files, q["question"])
        elif arm == "B":
            resp = platform_b.query(browser, q["question"], platform)
        else:
            svc = copy.copy(service)
            svc.corpus_tools = (
                CorpusTools(settings, version, excluded, retriever=service.retriever)
                if arm == "D"
                else None
            )
            resp = svc.answer(q["question"], AnswerMode.auto, on_delta=lambda delta: None).model_dump(
                mode="json"
            )
            record["prompt_version"] = prompt["version"]
        record.update(resp)
    except Exception as exc:
        record.update(status="error", error=type(exc).__name__, answer="")
        if hasattr(exc, "code") and type(exc.code) == int:
            record["http"] = exc.code
    record.update(seconds=round(time.monotonic() - t, 3), chat_usage=pool.usage if arm != "B" else None)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(record, ensure_ascii=False))
    temp.replace(path)


def order():
    rng = random.Random(612141)
    qs = [json.loads(line) for line in (DATA / "questions.jsonl").read_text().splitlines()]
    assert len(qs) == 60
    jobs = []
    for trial in range(1, 4):
        rng.shuffle(qs)
        for q in qs:
            arms = list("ABCD")
            rng.shuffle(arms)
            jobs.extend((a, trial, q) for a in arms)
    return jobs


if __name__ == "__main__":
    settings = Settings.load(Path(".env"))
    version, papers, excluded = corpus()
    db = Database(settings.database_path)
    prompt = PromptStore(db).current()
    db.engine.dispose()
    assert prompt["version"] == 22
    platform = platform_b.store()
    coverage = json.loads((OUT / "B-coverage.json").read_text())
    assert len(coverage) == 61 and all(
        coverage[p["id"]]["parse_status"] == "completed"
        and coverage[p["id"]]["file_name"] == p["file"]
        and coverage[p["id"]]["file_size"] == p["path"].stat().st_size
        for p in papers
    )
    for row in (DATA / "sealed.sha256").read_text().splitlines():
        digest, path = row.split("  ", 1)
        if path.endswith(("gold.json", "key.md", "questions.py")):
            continue
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    files = files_a.load_files(papers)
    client = OpenAICompatibleChatClient.from_values(settings.values)
    assert client.model_name == "deepseek-flash"
    service = build_answer_service(settings, version, excluded)
    service.prompt_snapshot = prompt
    chat_client.record_usage = usage
    jobs = order()
    print("ready", version, len(files), len(jobs), flush=True)
    try:
        with closing(platform_b.login()) as browser, ThreadPoolExecutor(max_workers=16) as executor:
            pending = [executor.submit(execute, j) for j in jobs]
            for i, done in enumerate(as_completed(pending), 1):
                done.result()
                if i % 12 == 0:
                    print("completed", i, flush=True)
    finally:
        close_answer_service(service)
