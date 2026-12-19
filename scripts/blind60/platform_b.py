"""Operate only the temporary localhost WeKnora stack for the blind benchmark."""

import sys, time, json, collections, re
from pathlib import Path
import httpx
from contextlib import closing
from sc_rag.settings import Settings

BASE = "http://127.0.0.1:18962/api/v1"
ROOT = Path("reports/lidar-blind60")
LOCAL = ROOT / ".local"
STATE = LOCAL / "weknora.json"


def store():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**kw):
    STATE.write_text(json.dumps({**store(), **kw}))


def call(c, method, path, **kw):
    r = c.request(method, path, **kw)
    if r.status_code not in (200, 201, 202):
        try:
            obj = r.json()
            err = obj.get("error") or obj.get("message")
            if isinstance(err, dict):
                err = err.get("message")
            msg = re.sub("[A-Za-z0-9_-]{24,}", "[redacted]", str(err))[:140]
        except Exception:
            msg = "non-json"
        raise ValueError((path, r.status_code, msg))
    return r.json()


def login(register=False):
    c = httpx.Client(base_url=BASE + "/", timeout=150, trust_env=False)
    creds = dict(line.split("=", 1) for line in (LOCAL / "docker.env").read_text().splitlines())
    info = dict(email="bench60@example.invalid", password=creds["LOCAL_LOGIN"][:24] + "a!6Q")
    if register:
        call(c, "POST", "auth/register", json=dict(**info, username="blind60"))
    token = call(c, "POST", "auth/login", json=info)["token"]
    c.headers["Authorization"] = "Bearer " + token
    return c


def setup(c):
    v = Settings.load(Path(".env")).values
    for kind, name, url, key, provider, extra in [
        (
            "KnowledgeQA",
            v["SC_RAG_LLM_MODEL"],
            v["SC_RAG_LLM_BASE_URL"].rstrip("/") + "/v1",
            v["SC_RAG_LLM_API_KEY"],
            "generic",
            {},
        ),
        (
            "Embedding",
            v["EMBED_MODEL_NAME"],
            v["EMBED_BASE_URL"],
            v["EMBED_API_KEY"],
            "generic",
            dict(embedding_parameters=dict(dimension=1024, truncate_prompt_tokens=8192)),
        ),
        (
            "Rerank",
            v["RERANK_MODEL_NAME"],
            v["EMBED_BASE_URL"].split("/compatible-mode")[0]
            + "/api/v1/services/rerank/text-rerank/text-rerank",
            v["EMBED_API_KEY"],
            "aliyun",
            {},
        ),
    ]:
        if kind in store():
            continue
        obj = call(
            c,
            "POST",
            "models",
            json=dict(
                name=name,
                display_name=name,
                type=kind,
                source="remote",
                is_default=True,
                parameters=dict(base_url=url, api_key=key, provider=provider, **extra),
            ),
        )["data"]
        print("created", kind, name, flush=True)
        save(**{kind: obj["id"]})
    if "kb" not in store():
        kb = dict(
            name="LiDAR blind 60",
            type="document",
            embedding_model_id=store()["Embedding"],
            summary_model_id=store()["KnowledgeQA"],
            chunking_config=dict(
                chunk_size=512,
                chunk_overlap=100,
                separators=["\n\n", "\n", "。", ". "],
                enable_parent_child=True,
                parent_chunk_size=4096,
                child_chunk_size=384,
            ),
            storage_provider_config={"provider": "local"},
            indexing_strategy=dict(
                vector_enabled=True, keyword_enabled=True, wiki_enabled=False, graph_enabled=False
            ),
        )
        obj = call(c, "POST", "knowledge-bases", json=kb)["data"]
        save(kb=obj["id"])
        print("created kb", obj.get("chunking_config"), obj.get("indexing_strategy"))


def check(c):
    state = store()
    files = state.get("files", {})
    counts = collections.Counter()
    stats = {}
    for pid, docid in files.items():
        k = call(c, "GET", f"knowledge/{docid}")["data"]
        status = k.get("parse_status")
        counts[status] += 1
        stats[pid] = {
            key: k.get(key)
            for key in [
                "file_name",
                "parse_status",
                "file_size",
                "summary_status",
                "enable_status",
                "created_at",
                "updated_at",
            ]
        }
        if status == "failed":
            print(pid, re.sub("[A-Za-z0-9_-]{24,}", "[redacted]", k.get("error_message", ""))[:130])
    print("B status", counts, flush=True)
    (ROOT / "B-coverage.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return counts


def upload(c, n):
    from corpus import corpus

    state = store()
    files = state.get("files", {})
    if not files:
        save(start=time.time())
    for p in corpus()[1][:n]:
        if p["id"] in files:
            continue
        with p["path"].open("rb") as f:
            obj = call(
                c,
                "POST",
                f"knowledge-bases/{state['kb']}/knowledge/file",
                files={"file": (p["file"], f, "application/pdf")},
            )["data"]
        files[p["id"]] = obj["id"]
        save(files=files)
        print("uploaded", len(files), obj.get("parse_status"), flush=True)
        if n > 1:
            time.sleep(1.2)
    check(c)


if __name__ == "__main__":
    op = sys.argv[1]
    with closing(login(op == "register")) as client:
        if op in ["register", "setup"]:
            setup(client)
        if op == "upload":
            upload(client, int(sys.argv[2]))
        if op == "check":
            check(client)


def query(c, question, info):
    sid = call(c, "POST", "sessions", json={"title": "Evaluation"})["data"]["id"]
    body = dict(
        query=question,
        knowledge_base_ids=[info["kb"]],
        knowledge_ids=[],
        agent_enabled=False,
        agent_id="builtin-quick-answer",
        web_search_enabled=False,
        summary_model_id=info["KnowledgeQA"],
        disable_title=True,
    )
    answers = []
    events = []
    refs = []
    errors = []
    with c.stream("POST", "knowledge-chat/" + sid, json=body) as r:
        if r.status_code != 200:
            raise RuntimeError("WeKnora_HTTP_" + str(r.status_code))
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            if line[5:].strip() in ("", "[DONE]"):
                continue
            v = json.loads(line[5:].strip())
            kind = v.get("response_type")
            if kind not in events:
                events.append(kind)
            if kind == "answer":
                answers.append(v.get("content", ""))
            if kind == "error":
                errors.append(re.sub(r"[A-Za-z0-9_-]{24,}", "[redacted]", v.get("content", ""))[:180])
            if kind == "references":
                refs = v.get("knowledge_references") or []
    return dict(
        answer="".join(answers),
        status="error" if errors or not answers else "answered",
        events=events,
        refs=[
            {
                k: r.get(k)
                for k in (
                    "id",
                    "knowledge_title",
                    "knowledge_filename",
                    "knowledge_id",
                    "metadata",
                    "seq",
                    "chunk_index",
                    "page",
                    "page_number",
                    "chunk_id",
                    "score",
                    "source_spans",
                    "source_locations",
                    "start_page",
                    "end_page",
                    "content",
                )
                if r.get(k) != None
            }
            for r in refs
        ],
        errors=errors,
    )
