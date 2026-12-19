# PaperRAG · SC-RAG

PaperRAG is a single-user research assistant for PDF libraries. It supports
page-grounded answers, literal full-text counts, bounded tool exploration and
multi-paper reviews. The original 50-paper stochastic-computing corpus is a
separate demo and evaluation fixture.

PaperRAG builds on [SC-RAG-Agent](https://github.com/sylviaedward/SC-RAG-Agent/tree/d2937c44329535708354353e1dda8e17ba070980). See [WeKnora attribution](licenses/WeKnora-MIT.txt) for the adapted components.

**[中文源码阅读指南](docs/architecture.md)** · [架构图](docs/architecture.svg) · [Managed deployment](docs/backend-operations.md) · [MCP for Codex](docs/mcp-server.md)

![PaperRAG managed architecture](docs/architecture.svg)

## Backend module map

| Layer | Main entry points | Responsibilities |
| --- | --- | --- |
| [API](src/sc_rag/api/) | [App and readiness](src/sc_rag/api/__init__.py), [chat](src/sc_rag/api/chat.py), [sessions and SSE](src/sc_rag/api/sessions.py), [documents](src/sc_rag/api/documents.py), [prompts](src/sc_rag/api/prompts.py), [full text](src/sc_rag/api/corpus.py) | Validate HTTP input, select the request path and return responses |
| [Services](src/sc_rag/services/) | [Runtime assembly](src/sc_rag/services/runtime.py), [visibility](src/sc_rag/services/visibility.py), [documents](src/sc_rag/services/documents.py), [sessions](src/sc_rag/services/sessions.py) | Build an answer service for the pinned snapshot, handle uploads, publish indexes and present history |
| [Repositories](src/sc_rag/repositories/) | [Database](src/sc_rag/repositories/database.py), [schema](src/sc_rag/repositories/schema.py), [runs](src/sc_rag/repositories/runs.py), [jobs](src/sc_rag/repositories/jobs.py), [events](src/sc_rag/repositories/events.py) | Own SQLite queries, transaction boundaries and lease checks |
| [Workers](src/sc_rag/workers/) | [CLI](src/sc_rag/workers/cli.py), [dispatcher](src/sc_rag/workers/dispatch.py), [executor](src/sc_rag/workers/execution.py), [retry policy](src/sc_rag/workers/retry.py) | Deliver durable jobs to RQ, renew leases, execute work and recover interrupted tasks |

A managed question enters through `POST /sessions/{session_id}/runs`. One SQLite
transaction records the question, history, prompt version, index version and
pending job. The dispatcher sends the job ID to RQ. The answer worker appends
progress events and commits the assistant message, terminal event, run and job
status together. SSE readers resume from SQLite using the last event ID.

The public process entry points remain `sc_rag.api:app` and
`python -m sc_rag.workers`. Existing RQ jobs still resolve
`sc_rag.tasks.run_job`. See [managed backend operations](docs/backend-operations.md).

## From PDF to retrieved evidence

| Task | Start here | Related modules |
| --- | --- | --- |
| Read PDF pages | [Managed PDF parsers](src/sc_rag/ingestion/parsers.py) or the [manifest CLI](src/sc_rag/ingestion/manifest.py) | [Page offsets and checksums](src/sc_rag/ingestion/pages.py) |
| Build parent and child chunks | [Parent and child construction](src/sc_rag/ingestion/parent_child.py) | [Structural boundaries](src/sc_rag/ingestion/structure.py), [tables](src/sc_rag/ingestion/table_regions.py), [bibliography](src/sc_rag/ingestion/bibliography.py), [validation](src/sc_rag/ingestion/validation.py) |
| Publish a managed snapshot | [Version publication](src/sc_rag/ingestion/publication.py) | [Vector reuse and collection construction](src/sc_rag/ingestion/indexing.py) |
| Retrieve candidates | [HybridRetriever.search](src/sc_rag/retrieval/hybrid.py) | [BM25](src/sc_rag/retrieval/bm25.py), [embeddings](src/sc_rag/retrieval/embeddings.py), [local vector search](src/sc_rag/retrieval/dense.py), [Qdrant](src/sc_rag/retrieval/qdrant_store.py) |
| Rank and assemble evidence | [RRF](src/sc_rag/retrieval/fusion.py) → [deduplication](src/sc_rag/retrieval/diversity.py) → [optional reranking](src/sc_rag/retrieval/rerank.py) → [MMR and paper limits](src/sc_rag/retrieval/diversity.py) | [Parent merging and near-duplicate filtering](src/sc_rag/retrieval/context.py), [context budget](src/sc_rag/qa/evidence.py) |

Use `sc_rag.ingestion` and `sc_rag.retrieval` for new imports. Existing scripts
and the `sc_rag.ingest`, `sc_rag.search`, `sc_rag.dense` and `sc_rag.hybrid`
command-line entry points still work. Index formats and IDs are unchanged.

## Where to follow a question

Start at [GroundedAnswerService.answer](src/sc_rag/answering.py). It routes corpus
exploration and exhaustive searches to the [tool agent](src/sc_rag/tool_agent.py).
For a grounded answer, each request gets its own [AnswerRun](src/sc_rag/qa/context.py)
with the source scope, prompt settings, callbacks and trace.

| Stage | Responsibilities | Output |
| --- | --- | --- |
| [Retrieve](src/sc_rag/qa/retrieval.py) | Read a requested region or search the index, supplement missing papers and check coverage | `EvidencePlan` |
| [Generate](src/sc_rag/qa/generation.py) | Build the prompt, decode the draft, handle evidence recovery and repair invalid output | `GeneratedAnswer` with the exact span map used for that draft |
| [Finalize](src/sc_rag/qa/finalize.py) | Check support, resolve citations, merge duplicate claims and render the response | `AnswerResponse` |

Any stage can return an abstention. The [evidence loop](src/sc_rag/agent/grounding.py)
owns the recovery policy. Retrieval calls it before generation, and generation can
request a second pass when the draft exposes missing evidence.

### Agent decisions and tool execution

[Routing](src/sc_rag/agent/routing.py) distinguishes ordinary questions, literal
counts and open-ended exploration. [tool_agent.py](src/sc_rag/tool_agent.py)
remains the public tool entry point. Both tool routes share per-request
[limits and event callbacks](src/sc_rag/agent/state.py).

- **Literal matches** — [fulltext.py](src/sc_rag/agent/fulltext.py) follows offsets,
  checks scan coverage and pagination separately, then verifies the reported totals.
- **Deep search** — [exploration.py](src/sc_rag/agent/exploration.py) asks for
  tool calls and decides when to stop. [executor.py](src/sc_rag/agent/executor.py)
  checks the tool name, rejects repeated calls and retains attributable excerpts.
  Synthesis uses the grounded answer stages with only the collected passages.
- **Evidence recovery** — `EvidenceLoop.prepare()` uses
  [assessment.py](src/sc_rag/agent/assessment.py) to identify gaps before generation.
  [references.py](src/sc_rag/agent/references.py) matches in-text citations with
  bibliography entries within each paper. `EvidenceLoop.retry()` uses gaps reported
  in a draft. Both passes use [recovery.py](src/sc_rag/agent/recovery.py) to find
  passages and preserve supported evidence within the context budget.

The [tool implementations](src/sc_rag/tools/corpus.py) are shared with the
[local MCP server](src/sc_rag/mcp_server.py). HTTP and MCP reads use the same
[snapshot checks](src/sc_rag/tools/access.py). The internal agent calls Python
directly. Full-text reports are assembled in [tools/report.py](src/sc_rag/tools/report.py).

## Design decisions

- **Grounding contract:** the model can cite only application-issued span IDs; excerpts and PDF pages are resolved from trusted retrieval metadata.
- **Deterministic multi-step retrieval:** missing aliases trigger targeted retrieval and comparison questions with insufficient candidates receive one query rewrite; the rule-driven policy keeps grounding predictable and records each step in `agent_trace`.
- **Cross-Encoder rerank:** the hybrid candidate set is reranked after bi-encoder retrieval; `rrf_score` breaks score ties, and `--no-reranker` disables this stage for ablation.
- **Fail-closed behavior:** malformed output, unknown spans, insufficient evidence, and incomplete comparisons produce an abstention.
- **Two-pass review:** each paper is reduced to typed facts before a synthesis pass combines only validated facts.
- **Reproducible evaluation:** the 58-question benchmark (50 answerable and 8 unanswerable) records retrieval metrics, citation-contract checks, latency, repair counts, and failure attribution as JSON.

## Run modes

For a persistent library with uploads, background jobs and resumable sessions,
start with the [managed setup](docs/backend-operations.md). The following
options cover the original artifact-based demo.

| Mode | Use case | Requirements |
| --- | --- | --- |
| **Cloud development** | Build the corpus, run evaluations, inspect traces, and develop in Codespaces | Python, Poppler, corpus archives, and model credentials |
| **Local lightweight run** | Run the API and Streamlit directly on a workstation | Python 3.11+, Poppler, generated artifacts, and model credentials |
| **Containerized demo** | Run the API and UI together with Docker Compose | Docker Compose, generated artifacts, and one LLM variable group in `.env` |

Cloud development and containerized deployment use the same source code but
have separate dependency and artifact preparation steps.

## Quick start: local development

Python 3.11+ and Poppler are required. In a new environment:

```bash
make system-deps
make setup
make test
```

To build the local corpus index, place the supplied `SC_Liter*.zip` archives
under `imports/`:

```bash
mkdir -p imports
make import-corpus ARCHIVES="imports/SC_Liter*.zip"
make manifest
make ingest
make dense-index
```

If the archives contain additional papers, select the canonical 50-paper
manifest during preparation:

```bash
make prepare-corpus ARCHIVES="imports/SC_Liter*.zip"
make manifest
make ingest
```

Configure one complete OpenAI-compatible LLM variable group:

```text
DEEPSEEK_BASE_URL + DEEPSEEK_API_KEY + DEEPSEEK_MODEL_ID
```

`OPENAI_*` and `SC_RAG_LLM_*` groups are also supported. Credentials are read
from the environment and are not committed.

Run the API and UI in separate terminals:

```bash
make api PORT=8000
make setup-ui
make ui
```

Open the forwarded Streamlit port `8501`. A command-line request can be sent
with:

```bash
make answer QUERY="单极格式下什么逻辑门实现乘法？" ANSWER_MODE=fundamentals
```

The Streamlit workspace displays the answer, claim-level citations with paper
alias, PDF page, and excerpt, and an expandable agent trace.

See [the managed workspace](ui/managed.py) and [answer rendering](ui/presentation.py).

### Containerized demo

The Compose deployment now uses Qdrant for dense retrieval and retains local
BM25 plus application-side RRF. Qdrant stores vectors and metadata in the named
`qdrant_storage` volume. Canonical text still comes from `artifacts/chunks.jsonl`.
The current migration supports the public corpus, including parent/child
chunking; private workspaces and authentication are subsequent phases.

Prepare chunks using the corpus import/ingest steps above, configure an LLM in
`.env`, then bootstrap in this order:

```bash
docker compose up -d qdrant
docker compose build api
docker compose run --rm --no-deps api python scripts/build_qdrant_index.py
docker compose up -d api ui
curl --fail http://127.0.0.1:8000/ready
```

`/ready` reports `hybrid_rrf_qdrant`. It returns 503 if Qdrant is unreachable,
the collection is missing/incomplete, or the corpus/model does not match.
The bootstrap command may be retried after Qdrant starts; repeating the same
corpus import upserts the same UUIDs. Changed text, IDs or embedding models
require a new `SC_RAG_QDRANT_COLLECTION` and reindexing; old collections are
never automatically deleted. Do not change a live collection externally.
The service checks Qdrant on readiness and search; `/health` only checks the
local corpus. `/search` and `/literature-review` retain their BM25 paths.

For host-side Python development, expose Qdrant on localhost explicitly:

```bash
docker compose -f docker-compose.yml -f docker-compose.qdrant-local.yml up -d qdrant
make setup-qdrant
export SC_RAG_QDRANT_URL=http://127.0.0.1:6333
make qdrant-index
make api
```

Host commands read exported environment variables, not `.env` automatically.
Local embeddings also require `make setup-hybrid`; API embeddings use
`EMBED_BASE_URL`, `EMBED_API_KEY`, `EMBED_MODEL_NAME` and `--provider api`.
The `--model` flag selects the local model; API mode uses `EMBED_MODEL_NAME`.
An optional remote Qdrant API key is read from `SC_RAG_QDRANT_API_KEY`.
The standard Compose Qdrant service is internal-only with no public host port.
`docker compose down` preserves the index volume; `down -v` deletes it.

Compare NumPy and Qdrant on the same benchmark (requires both indexes):

```bash
.venv/bin/python scripts/evaluate_phase1.py --stages hybrid qdrant_hybrid \
  --qdrant-url http://127.0.0.1:6333 --qdrant-collection sc_rag_public_chunks
```

Both stages use the same candidate and diversity settings. Qdrant's approximate
search can differ from the NumPy exhaustive baseline, especially for ties at
the Top-K boundary; returned ties are sorted by `chunk_id`. No quality metrics
are claimed until the real corpus evaluation has run.

Run the unittest suite with `make test` or the full pytest suite with `make test-all` after installing the development extras below. Real-server tests use synthetic embeddings
and a temporary collection and need no LLM credentials:

```bash
SC_RAG_TEST_QDRANT_URL=http://127.0.0.1:6333 .venv/bin/python -m unittest discover \
  -s tests -p test_qdrant_integration.py -v
```

### Legacy NumPy mode

For the host-only NumPy backend, install the local development dependencies,
prepare `artifacts/`, and export one complete LLM variable group.

The artifact directory should contain:

```text
artifacts/chunks.jsonl
artifacts/dense/embeddings.npy
artifacts/dense/metadata.json
```

Then run:

```bash
# Export OPENAI_*, DEEPSEEK_*, or SC_RAG_LLM_* before starting.
SC_RAG_QDRANT_URL= make api
# In another terminal:
make ui
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
```

Open `http://127.0.0.1:8501` for the UI and
`http://127.0.0.1:8000/docs` for the API schema.

For the Qdrant Compose deployment, useful operations are:

```bash
docker compose ps
docker compose logs -f --tail=100
docker compose down
```

If the host ports are occupied, choose different host ports:

```bash
SC_RAG_API_PORT=8001 SC_RAG_UI_PORT=8502 docker compose up --build -d
```

Without `SC_RAG_QDRANT_URL`, the host API uses `hybrid_rrf` when dense artifacts
are present. When they are unavailable, `/ready` reports `bm25_fallback`.

## Live decision trace

The managed UI creates a run with `POST /sessions/{session_id}/runs`, then
subscribes to `GET /runs/{run_id}/events`. A `step` describes a real operation.
A `delta` contains draft text. Use `result` as the final answer and handle
`error` as a terminal failure. The client resumes with `Last-Event-ID` and
ignores previously seen sequence numbers. SQLite retains the event history.

The compatibility endpoints `POST /answer` and `POST /answer/stream` use the
worker when managed mode is enabled. The managed stream returns `X-Run-ID`
for recovery. In standalone mode they run in-process without durable replay.

## Optional API reranking

The `/answer` service can use Alibaba `qwen3-rerank` after RRF fusion and before
paper/parent diversity and parent-context expansion. It scores child title/text,
not full parents, and does not require rebuilding embeddings or Qdrant indexes.

```dotenv
SC_RAG_RERANK_PROVIDER=dashscope
SC_RAG_RERANK_K=30
SC_RAG_RERANK_TIMEOUT=30
RERANK_MODEL_NAME=qwen3-rerank
```

By default, the adapter derives the native DashScope rerank endpoint from
`EMBED_BASE_URL` and reuses `EMBED_API_KEY`. Optional `RERANK_BASE_URL` and
`RERANK_API_KEY` override these; changing origin requires an explicit rerank key.
Only HTTPS Alibaba Cloud endpoints are accepted. Keep keys in ignored `.env`.
Host Python processes require environment loading; restart the API after changes.
Compose passes the same configuration to its API container.

Set `SC_RAG_RERANK_PROVIDER=none` to disable (repository default). A configured
reranker fails explicitly on API or response errors; it never silently falls
back to unreranked results. The adapter validates candidate indexes and finite
scores, and maps API-ranked results back to original input order before sorting.
There are no automatic retries for rerank requests. Readiness exposes `reranker`
and checks Qdrant, but does not make a billable model probe.

The default retrieves up to 40 children per source, reranks the first 30 fused
candidates, then applies diversity and parent expansion. This pre-rerank cutoff
can reduce paper coverage compared with the untruncated RRF baseline. Explicit
paper supplementation still uses its existing BM25 fallback path. `/search` and
the literature-review tab retain their original BM25 path; this setting applies
to the grounded `/answer` endpoint. Existing CLI/evaluation builders remain
explicitly configured, not implicitly changed by this API setting.

The deployed pilot comparison is recorded in
`artifacts/selected-20261104/pilot20-rerank-comparison.json`: on 18 answerable draft
questions, HitAny@10 stayed 1.0, HitAll@10 stayed 0.9444, MRR changed from 0.963
to 1.0. Mean retrieval latency was approximately 237 ms without and 507 ms with
reranking in this single run. These are paper-level development-pilot results,
not held-out evidence-level or answer-correctness guarantees.

## Evaluation

### Parent/child chunks

New `make ingest` runs produce `artifacts/chunks.jsonl` (children) and
`artifacts/parents.jsonl` (parents). Defaults: parents up to 4096 characters
with shared `--chunk-overlap` (default 50); children up to 384 with overlap
computed as `child_chars // 5` (76 by default).
Sizes count characters in normalized extracted text, not tokens. Parents are
split over the document, not constrained to PDF pages; page-offset maps retain
exact citation pages. The v3 splitter preserves and labels bibliography entries.
See [structure-aware chunking](docs/chunking.md) for the boundary rules and offline audit.
Long paragraphs are bounded even when they contain no sentence delimiters.

BM25, dense retrieval and optional reranking use child text. After retrieval,
the application resolves parent context from the sidecar, deduplicates parents
and applies its existing context budget. Truncated context is anchored at the
highest-ranked matching child. The hybrid paper quota and final hit limit count
distinct parents, so sibling children do not displace other parent contexts.
Other matched children of the same parent are
recorded for provenance but may lie outside the final budgeted window.
Every returned span excerpt is taken from that parent, with the original page.
Citation `chunk_id` identifies the parent; `matched_child_ids` records retrieval
matches. Flat legacy citations keep their original chunk IDs and an empty list.
`agent_trace` includes `expand_parent_context` when expansion occurs.
The former 1400-character per-context cap is removed; grounded answers retain
their total 14000-character budget and 10-context limit. Literature reviews
retain their separate total budget. Evidence spans remain page-local.
Parent sizes support 512–8192 in steps of 64; child sizes support 64–2048 in
steps of 32 (not larger than the parent). See `docs/chunking.md` for details.

Example migration (requires local source PDFs):

```bash
.venv/bin/python -m sc_rag.ingestion.manifest --output artifacts/parent-child/chunks.jsonl
export SC_RAG_INDEX=artifacts/parent-child/chunks.jsonl
export SC_RAG_QDRANT_COLLECTION=sc_rag_parent_child_v2
.venv/bin/python scripts/build_qdrant_index.py --chunks "$SC_RAG_INDEX"
make api
```

The parent sidecar must be named `parents.jsonl` next to the selected child file.
Both files are required when deploying hierarchical indexes. Compose currently
mounts and selects `artifacts/chunks.jsonl`, so use `make ingest` with its default
output for Compose and set a fresh collection name in `.env`. Restart API after
switching artifacts; do not regenerate files in a live serving directory.
Missing parents, changed text, invalid offsets or mismatched paper/page metadata
fail validation. Keep old artifacts/collections until migration is verified.
Use `python -m sc_rag.ingestion.manifest --chunking legacy` for the old flat layout; the
loader ignores an unused parent sidecar for flat chunks.

For a controlled comparison, retain separate flat and parent/child artifact
directories and collections, then run `scripts/evaluate_phase1.py` for each
using the same benchmark, candidate counts and model. Existing answer-evaluation
scripts read `artifacts/chunks.jsonl`; use separately prepared working copies
with each layout at that location and its corresponding Qdrant collection
to assess citation and answer quality.
No real-corpus improvement is claimed from fixture tests alone.

The benchmark contains 50 answerable and 8 unanswerable questions. Run the
complete answer evaluation with:

```bash
make evaluate-phase4
```

For the reranker ablation, run:

```bash
python scripts/run_reranker_ablation.py
```

The script compares `no_reranker` and `reranker` on the same 58 questions and
writes `reports/reranker_ablation.json`. It reports Top-5 recall, answerable
accuracy, abstain correctness, and retrieval/end-to-end p50 and p95 latency.
The clean-checkout status and the prerequisites for producing these metrics
are documented in [reports/evaluation_status.md](reports/evaluation_status.md).

To inspect the ten human-reviewed attribution cases:

```bash
python scripts/generate_phase4_human_review.py
```

Generated indexes, traces, raw PDFs, and source benchmark documents are
excluded from Git. The tracked [evaluation status report](reports/evaluation_status.md)
records the checks that can run in a clean checkout and the inputs required for
the full model evaluation.

## Repository map

```text
src/sc_rag/
  api/                 FastAPI routes and readiness
  services/            document lifecycle, sessions, runtime assembly
  repositories/        SQLite schema and transactional operations
    migrations/        Alembic migrations packaged with the database layer
  workers/             RQ dispatch, job execution and retries
  ingestion/           PDF parsing, parent/child chunks and publication
  retrieval/           BM25, dense search, fusion, ranking and context merging
  qa/                  evidence, prompts, generation and citation validation
  agent/               routing, tool exploration and evidence recovery
  tools/               read-only paper tools, shared access and reports
  answering.py         GroundedAnswerService and answer CLI
  tool_agent.py        tool entry point and exploration limits
  mcp_server.py        read-only MCP server over stdio
  literature_review.py two-pass paper extraction and synthesis
  _compat/             lazy adapters for old sc_rag.* imports and commands
ui/                    Streamlit workspace, sessions and presentation
scripts/               operations and evaluation scripts
tests/                 unit, contract and integration tests
```

Use the owning packages for new imports. Keep `sc_rag.tasks.run_job` stable
for existing RQ jobs and `sc_rag.persistence` for migration and script imports.

### Development checks

```bash
.venv/bin/python -m pip install -e '.[dev,qdrant,mcp,docreader,ui,observability]'
make format-check
make test-all
```

`make format` applies Black to the application and UI, excluding generated
protobuf code and frozen migrations. Integration tests use `SC_RAG_TEST_REDIS_URL` and
`SC_RAG_TEST_QDRANT_URL`. Point them only at disposable test services.

## API contract

- `GET /health` — indexed corpus readiness
- `GET /ready` — answering readiness, model configuration, and active retriever
- `GET /search?q=...` — ranked citable chunks
- `POST /answer` — grounded answer with claims, citations, status, abstention reason, and optional `agent_trace` containing `steps`, `retrieval_rounds`, and `stop_reason`
- `POST /literature-review` — fact-bound multi-paper review and research ideas

See the [source guide](docs/architecture.md) for managed sessions, document
ingestion and full-text tools.

## Langfuse Cloud monitoring (optional)

Install `.venv/bin/python -m pip install '.[observability]'`. The tested SDK is
Langfuse 4.18.0 (OpenTelemetry); the container image includes this optional extra.
Copy the Base URL, Public Key and Secret Key from your Cloud project into `.env`:

```dotenv
SC_RAG_LANGFUSE_ENABLED=true
SC_RAG_LANGFUSE_CAPTURE_CONTENT=true
LANGFUSE_BASE_URL=
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
```

Use the URL shown by your Langfuse project. For native deployment, edit the
`.env` file in the checkout where you run PaperRAG. Restart the API and workers
with these variables loaded. Keep secrets local and out of version control.
Configuration placeholders have been added with monitoring disabled until setup.

Each answer creates a trace inside its executing worker. Child observations
cover retrieval, BM25, query embedding, Qdrant query, RRF, rerank, parent expansion,
evidence selection, prompt construction, model attempts, validation and abstention.
The final trace output contains the answer, citations and decision steps.
Cloud monitoring does not replace the existing live SSE UI and does not add token
streaming or durable replay. Other callers of shared instrumented helpers may
also emit observations; literature-review and ingestion are not complete traced
workflows in this version.

Full recording uploads questions, prompts, candidate/evidence texts and answers
to your Cloud project. Set `SC_RAG_LANGFUSE_CAPTURE_CONTENT=false` for metadata-only
observations. Credentials/headers and embedding vectors are not captured; configured
secret values are redacted from text. This is not general-purpose PII detection:
personal information in papers/questions is still uploaded in full-content mode.
Provider-reported usage is recorded when available; missing usage stays unknown.
Cloud cost estimates require matching provider pricing and are not a billing ledger.

Monitoring is optional and reporting errors do not change business responses.
Exports are batched in the background; API shutdown attempts a bounded final flush.
An abrupt process exit can lose buffered events. Existing generation continues on
SSE disconnect, as before. After setup, ask one question and verify the `answer`
trace and nested observations in the Cloud project. Offline tests do not prove
Cloud delivery; cloud smoke verification requires configured credentials.
