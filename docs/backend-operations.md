# Managed backend operations

Run from the repository root using the installed Python environment. Keep `.env` local and private; this guide contains no cloud credentials. Every command accepts `--env-file PATH` (default `.env`); Settings.load gives existing shell variables precedence. Native children receive the resolved settings and `SC_RAG_MANAGED=true`.

## Native lifecycle

On macOS use a TCP Redis URL such as `redis://127.0.0.1:6379/0` for native
workers. With RQ 2.12.0 and redis-py 6.4.0, a `unix://` URL passes a `path`
argument to the child process that the Redis constructor rejects. A successful
Redis ping alone does not verify job execution.

Install the project with its UI and retrieval extras first. Redis and Qdrant must already be reachable. Nothing in `start` launches Docker automatically. To provision only local dependencies explicitly:

```sh
docker compose -f docker-compose.managed.yml up -d redis qdrant
python -m sc_rag.operations migrate --env-file .env
python -m sc_rag.operations start --env-file .env
python -m sc_rag.operations status --env-file .env
python -m sc_rag.operations stop --env-file .env
```

Start launches API on 127.0.0.1:8000, UI on 127.0.0.1:8501 and separate ingest, answer and dispatch processes. SC_RAG_API_PORT and SC_RAG_UI_PORT override ports; configure SC_RAG_API_URL consistently for UI. An occupied port prevents any launch. Start backs up an existing database before running migrations. Logs, lock and an incrementally atomically saved PID ledger live under SC_RAG_DATA_DIR/operations. Processes detach from the terminal; this is not a crash-restarting service manager. No temporary scripts are required.

Restart means `stop` followed by `start`, using the same environment file and data directory. Partial launch failures retain records; inspect local logs, run stop, fix the cause and retry. Stop checks PID, cwd, full command and OS creation time before SIGTERM; it never escalates to SIGKILL. macOS requires `lsof`; Linux uses /proc for cwd. Unverifiable live processes require manual inspection. Do not delete a ledger until you have independently verified its processes are gone. Health output reports only booleans/states, never provider URLs, credentials or response bodies. Process identity checks minimize PID reuse risk but are not an OS-level atomic identity-and-signal primitive.

## Containers

Use the managed file alone; it extends the main services and inherits API environment settings, while replacing published ports with localhost bindings. Requires Docker Compose supporting `!override` (2.24.4+) and `!reset`. Do not combine it with `-f docker-compose.yml`, which can change merge behavior.

```sh
docker compose -f docker-compose.managed.yml up -d --build
docker compose -f docker-compose.managed.yml stop
```

Artifacts are writable and persisted on the host; managed SQLite data is inside artifacts/managed. Redis 7.4.2 uses append-only persistence in redis_data. Qdrant retains qdrant_storage. Workers inherit the full API settings, without API ports or API health checks. Alembic reads the [packaged migrations](../src/sc_rag/repositories/migrations/) from `sc_rag.repositories`. The Docker image includes them through `COPY src ./src`. Do not run native and container API/UI concurrently on the same ports or database. Avoid printing `docker compose config` into shared logs because resolved environment values can contain secrets.

## Backup and rollback

`python -m sc_rag.operations backup --env-file .env` uses SQLite's online backup API, including committed WAL contents, and writes a uniquely named private backup under SC_RAG_DATA_DIR/backups. Migrate makes that backup before applying Alembic head. An absent database needs no backup. This is a database backup only: separately snapshot artifact generations, original uploads and Qdrant collections for a complete recovery point.

For rollback, stop API and all workers first (use Compose stop for container deployments). Preserve the failed database and its WAL/SHM companions for diagnosis. Restore the selected SQLite backup to SC_RAG_DATABASE_PATH with no stale WAL/SHM companions, restore matching artifacts/Qdrant snapshots, and run the matching previous application revision. Do not start new code against an old schema without checking migration compatibility; start applies migrations again. Keep backups outside the deployment directory as well.

## Adopt an existing corpus

Use `python -m sc_rag.operations adopt --env-file PATH --chunks CHUNKS_JSONL --collection COLLECTION --parents PARENTS_JSONL --manifest MANIFEST_JSONL --repo-root REPOSITORY_ROOT`. The optional manifest contains one JSON object per line with `paper_id` and `relative_path`. Paths must resolve to existing files within repo-root; duplicate IDs are rejected. The CLI delegates to `CorpusService.adopt(..., originals={paper_id: Path})`. Source PDFs are copied into managed originals; sources are not deleted. CLI supplies embedding model identity only, without loading a local model or invoking an embedding API. Adoption backs up the database before migrations. The parent integration task owns real corpus adoption; CLI tests use fixtures.

## Verification and remaining limits

Native isolated integration passed with API 18000, UI 18501, Redis 16379 database 15 and Qdrant endpoint 16333. All five processes were verified, API/UI health returned ok, Redis PING succeeded, and both ingest/answer RQ workers registered idle with fresh heartbeats. Stop returned successfully and left an empty PID ledger. These checks did not call generation, ingest documents or mutate the real corpus. macOS framework Python executable aliases are normalized while retaining PID, command arguments, cwd and creation-time checks. Streamlit runs headless to avoid first-run prompts.

Status reads the Redis RQ registry, state and heartbeat ages; missing or stale workers are reported separately from Redis availability. It does not expose worker names, connection strings or exception messages. The dispatcher is not an RQ worker and has process-identity status only. Qdrant readiness is not probed by status. Native processes are not automatically restarted after crashes.

Managed Compose configuration passed `docker compose -f docker-compose.managed.yml config --quiet` without exposing resolved secrets. Container startup has not been exercised. UI receives SC_RAG_MANAGED=true. Operations remain local Unix-only tools, not a multiuser supervisor. Port checks have an unavoidable check-to-bind race; failed children retain their process records for inspection.
