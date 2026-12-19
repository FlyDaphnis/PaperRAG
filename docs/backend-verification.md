# Backend verification — 2026-11-15

Full pytest run with isolated Redis 16379 and Qdrant 16333: 232 passed,
1 skipped, 64 subtests passed. Model requests use a localhost fixture; no paid
generation/embedding calls were required for verification.

Verified PDF upload, subprocess RQ execution, answer events, cursor replay,
idempotent runs, vector reuse, deletion and historical citations. Reviewed lease
fencing now passes the original worker claim into document execution. Snapshot,
upload and parsed files are synced before database references are published.
These checks do not simulate physical power loss.

Existing corpus adopted twice with the same index ID: 45 documents, 45 versions,
8,418 chunks. All 45 original/copy SHA-256 pairs match the source manifest.
No reparsing or reembedding. Private configuration backup and database backups
are under artifacts/managed/backups; migration-report.json records counts.

New native deployment: http://127.0.0.1:8502 (UI), http://127.0.0.1:8001/docs
(API). Existing 8000/8501 services were retained. API, UI, ingest, answer and
dispatcher processes verified; Redis and both RQ worker heartbeats healthy.
Use the same port overrides for subsequent start/status commands:

```sh
SC_RAG_API_PORT=8001 SC_RAG_UI_PORT=8502 SC_RAG_API_URL=http://127.0.0.1:8001 \
  .venv/bin/python -m sc_rag.operations status --env-file .env
```

Limits: optional pinned upstream DocReader container extraction remains
unverified after registry/build connectivity failures. Controlled gRPC tests and
the five-category PyMuPDF fixture report are available separately. Native process
commands do not provide automatic process restart. Historical index metadata is
retained for provenance while obsolete large artifacts are garbage collected.
No commits or merges were made.
