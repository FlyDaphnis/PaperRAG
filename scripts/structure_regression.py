"""Run only the changed C/D arms against the frozen 60 questions. No gold access."""

import hashlib
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "blind60"))
import run
from sc_rag.persistence import Database
from sc_rag.prompt_settings import PromptStore

OUT = Path("reports/structure-v3-eval")


def main():
    run.OUT = OUT
    for row in (run.DATA / "sealed.sha256").read_text().splitlines():
        digest, path = row.split("  ", 1)
        if path.endswith(("manifest.json", "questions.jsonl", "run.py", "protocol.md")):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    run.settings = run.Settings.load(Path(".env"))
    db = Database(run.settings.database_path)
    run.prompt = PromptStore(db).current()
    db.engine.dispose()
    assert run.prompt["version"] == 22
    with sqlite3.connect(
        run.settings.database_path.as_uri() + "?mode=ro", uri=True
    ) as c:
        c.execute("BEGIN")
        run.version = json.loads(
            c.execute(
                "SELECT value FROM settings WHERE key='active_index_version'"
            ).fetchone()[0]
        )
        run.excluded = [
            p[0]
            for p in c.execute(
                "SELECT paper_id FROM documents WHERE deleted_at IS NOT NULL"
            )
        ]
        actual = [
            (
                pid,
                name,
                hashlib.sha256(
                    Path(json.loads(raw)["original_path"]).read_bytes()
                ).hexdigest(),
            )
            for pid, name, raw in c.execute(
                "SELECT paper_id,filename,payload FROM documents WHERE status='ready' AND deleted_at IS NULL ORDER BY filename"
            )
        ]
    published = json.loads((OUT / "publication.json").read_text())
    expected = json.loads((run.DATA / "manifest.json").read_text())
    assert (
        run.version == published["active"]
        and published["previous"] == expected["version"]
    )
    assert actual == [(p["id"], p["file"], p["sha256"]) for p in expected["papers"]]
    run.client = run.OpenAICompatibleChatClient.from_values(run.settings.values)
    assert run.client.model_name == "deepseek-flash"
    run.service = run.build_answer_service(run.settings, run.version, run.excluded)
    run.service.prompt_snapshot = run.prompt
    run.chat_client.record_usage = run.usage
    jobs = [j for j in run.order() if j[0] in ("C", "D")]
    assert len(jobs) == 360
    print("ready", run.version, len(actual), len(jobs), flush=True)
    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(run.execute, j) for j in jobs]
            for n, f in enumerate(as_completed(futures), 1):
                f.result()
                if n % 20 == 0:
                    print("completed", n, flush=True)
    finally:
        run.close_answer_service(run.service)
    raw = sorted((OUT / "raw").glob("*/*/*.json"))
    assert len(raw) == len(jobs)
    (OUT / "raw.sha256").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in raw)
    )


if __name__ == "__main__":
    main()
