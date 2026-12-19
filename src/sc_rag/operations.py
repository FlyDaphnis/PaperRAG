"""Local managed lifecycle; process records are never authority to kill by themselves."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
from types import SimpleNamespace
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from uuid import uuid4

from .settings import Settings


def identity(pid):
    """Read OS identity, failing closed if cwd or creation time cannot be verified."""
    try:
        command = subprocess.check_output(["ps", "-ww", "-p", str(pid), "-o", "command="], text=True).strip()
        born = subprocess.check_output(["ps", "-p", str(pid), "-o", "lstart="], text=True).strip()
        proc = Path(f"/proc/{pid}/cwd")
        if proc.exists():
            cwd = str(proc.resolve())
        else:
            rows = subprocess.check_output(
                ["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], text=True
            ).splitlines()
            cwd = next(row[1:] for row in rows if row.startswith("n"))
        if not command or not born:
            return None
        return dict(pid=pid, cwd=cwd, command=command, born=born)
    except (OSError, subprocess.SubprocessError, StopIteration):
        return None


def canonical_command(command):
    executable = str(Path(sys.executable).resolve())
    aliases = [sys.executable, executable]
    framework_app = Path(executable).parent.parent / "Resources/Python.app/Contents/MacOS/Python"
    if framework_app.is_file():
        aliases.append(str(framework_app))
    for alias in aliases:
        if command.startswith(alias + " "):
            return executable + command[len(alias) :]
    return command


def matches(record):
    current = identity(record["pid"])
    if current is None:
        return False
    return dict(current, command=canonical_command(current["command"])) == dict(
        record, command=canonical_command(record["command"])
    )


def save(path, records):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pids-")
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(records, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def check_ports(ports):
    sockets = []
    try:
        for port in ports:
            sock = socket.socket()
            sockets.append(sock)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                raise RuntimeError(f"Local port {port} is occupied; no processes started") from None
    finally:
        for sock in sockets:
            sock.close()


def backup(settings):
    source = settings.database_path
    if not source.is_file():
        return None
    target = settings.data_dir / "backups" / f'{time.strftime("%Y%m%d-%H%M%S")}-{uuid4().hex}.sqlite3'
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(target) as dst:
        src.backup(dst)
    target.chmod(0o600)
    return target


def migrate(settings):
    result = backup(settings)
    from .persistence import Database

    db = Database(settings.database_path)
    try:
        db.initialize()
    finally:
        db.engine.dispose()
    return result


def commands(settings):
    api_port = int(settings.values.get("SC_RAG_API_PORT", "8000"))
    ui_port = int(settings.values.get("SC_RAG_UI_PORT", "8501"))
    return {
        "api": [
            sys.executable,
            "-m",
            "uvicorn",
            "sc_rag.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(api_port),
        ],
        "ui": [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "ui/app.py",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(ui_port),
        ],
        **{
            q: [sys.executable, "-m", "sc_rag.workers", "--queue", q]
            for q in ("ingest", "answer", "dispatch")
        },
    }


def start(settings, path, records):
    if records:
        raise RuntimeError("Process ledger exists; inspect status and stop before starting")
    check_ports(
        [int(settings.values.get("SC_RAG_API_PORT", 8000)), int(settings.values.get("SC_RAG_UI_PORT", 8501))]
    )
    migrate(settings)
    env = dict(settings.values, SC_RAG_MANAGED="true")
    for name, argv in commands(settings).items():
        with (path.parent / f"{name}.log").open("ab") as log:
            child = subprocess.Popen(
                argv,
                cwd=Path.cwd(),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        record = None
        for _ in range(20):
            if child.poll() is not None:
                break
            record = identity(child.pid)
            if (
                record
                and record["cwd"] == str(Path.cwd())
                and canonical_command(record["command"]) == canonical_command(" ".join(argv))
            ):
                break
            time.sleep(0.05)
        if (
            not record
            or record["cwd"] != str(Path.cwd())
            or canonical_command(record["command"]) != canonical_command(" ".join(argv))
        ):
            raise RuntimeError(f"{name} did not yield a verifiable identity; inspect logs")
        records[name] = record
        save(path, records)
        time.sleep(0.2)
        if child.poll() is not None:
            raise RuntimeError(f"{name} exited; inspect logs and stop before retrying")


def stop(path, records):
    for name, record in list(records.items()):
        if not matches(record):
            # Keep unverifiable live records for operator inspection; never signal them.
            if identity(record["pid"]) is not None:
                raise RuntimeError(f"{name}: process identity changed; refusing to signal")
            try:
                os.kill(record["pid"], 0)
            except ProcessLookupError:
                del records[name]
                save(path, records)
                continue
            raise RuntimeError(f"{name}: cannot verify live process; refusing to signal")
        os.kill(record["pid"], signal.SIGTERM)
        for _ in range(100):
            if not matches(record):
                break
            time.sleep(0.1)
        if matches(record):
            raise RuntimeError(f"{name} did not stop; record retained, no forced kill")
        del records[name]
        save(path, records)


def queue_status(settings):
    from redis import Redis
    from rq import Worker

    result = {"redis": "unavailable", "rq": {"ingest": [], "answer": []}}
    connection = Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
    try:
        connection.ping()
        result["redis"] = "ok"
        for worker in Worker.all(connection=connection):
            heartbeat = worker.last_heartbeat
            age = (
                (datetime.now(timezone.utc) - heartbeat.replace(tzinfo=timezone.utc)).total_seconds()
                if heartbeat
                else None
            )
            state = worker.get_state()
            state = state if state in ("idle", "busy", "suspended", "started") else "unknown"
            for queue in worker.queue_names():
                if queue in result["rq"]:
                    result["rq"][queue].append(
                        {
                            "state": state,
                            "heartbeat_age_seconds": round(age, 1) if age is not None else None,
                            "fresh": age is not None and 0 <= age <= worker.worker_ttl,
                        }
                    )
        result["rq_status"] = (
            "ok"
            if all(any(w["fresh"] for w in workers) for workers in result["rq"].values())
            else "missing-or-stale"
        )
    except Exception:
        result["rq_status"] = "unavailable"
    finally:
        connection.close()
    return result


def manifest_originals(manifest_path, repo_root):
    if manifest_path is None:
        return {}
    root = Path(repo_root).resolve()
    originals = {}
    for line in Path(manifest_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        source = (root / row["relative_path"]).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError("Manifest original is missing or outside repo root")
        paper_id = row["paper_id"]
        if paper_id in originals:
            raise ValueError("Duplicate manifest paper ID")
        originals[paper_id] = source
    return originals


def adopt(settings, chunks=None, collection=None, parents=None, manifest_path=None, repo_root=None):
    from .ingestion.publication import CorpusService
    from .persistence import Database

    chunks = chunks or Path(settings.values.get("SC_RAG_INDEX", "artifacts/chunks.jsonl"))
    collection = collection or settings.values.get("SC_RAG_QDRANT_COLLECTION")
    if not collection:
        raise ValueError("Adoption requires a collection")
    originals = manifest_originals(manifest_path, repo_root or Path.cwd())
    migrate(settings)
    db = Database(settings.database_path)
    try:
        # Adoption only needs embedding identity for manifest validation, never encode().
        provider = settings.values.get("SC_RAG_EMBEDDING_PROVIDER", "local")
        model = (
            settings.values.get("EMBED_MODEL_NAME", "")
            if provider == "api"
            else settings.values.get("SC_RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
        )
        result = CorpusService(db, settings, embedder=SimpleNamespace(model_name=model)).adopt(
            chunks, collection, parents, originals=originals
        )
        return {"index_version_id": result["id"]}
    finally:
        db.engine.dispose()


def status(settings, records):
    result = {
        name: ("verified-running" if matches(record) else "stale-or-unverifiable")
        for name, record in records.items()
    }
    for name, port, endpoint in [
        ("api", settings.values.get("SC_RAG_API_PORT", "8000"), "/health"),
        ("ui", settings.values.get("SC_RAG_UI_PORT", "8501"), "/_stcore/health"),
    ]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}{endpoint}", timeout=2) as response:
                result[name + "_health"] = "ok" if response.status == 200 else "unhealthy"
        except Exception:
            result[name + "_health"] = "unavailable"
    result.update(queue_status(settings))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status", "migrate", "backup", "adopt"])
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--collection")
    parser.add_argument("--parents", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        settings = Settings.load(args.env_file)
        settings.install_environment_defaults()
        directory = settings.data_dir / "operations"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "pids.json"
        with (directory / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            records = json.loads(path.read_text()) if path.exists() else {}
            if args.action == "start":
                start(settings, path, records)
            elif args.action == "stop":
                stop(path, records)
            elif args.action == "status":
                print(json.dumps(status(settings, records)))
            elif args.action in ("backup", "migrate"):
                result = globals()[args.action](settings)
                print(str(result) if result else "No existing database to back up")
            else:
                print(
                    json.dumps(
                        adopt(
                            settings,
                            args.chunks,
                            args.collection,
                            args.parents,
                            args.manifest,
                            args.repo_root,
                        )
                    )
                )
        return 0
    except Exception as exc:
        # Do not echo library exception messages: they may contain credentials/URLs.
        print(f"Operation failed ({type(exc).__name__}); inspect local logs/configuration", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
