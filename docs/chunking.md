# Chunking policy

SC-RAG extracts text page by page and stores `paper_id`, alias, PDF page, and
chunk identity with every chunk. Page-aware chunks preserve the citation unit
that a researcher can open in the source PDF and prevent a claim from being
grounded only by text copied from a neighboring page.

Default ingestion uses document-wide parents of at most 4,096 characters with
shared `--chunk-overlap` (default 50), and children of at most 384 characters
with overlap derived as `child_chars // 5` (76 by default).
Parent size is configurable from 512 to 8192 in steps of 64; child size from
64 to 2048 in steps of 32, and cannot exceed parent size. Shared overlap accepts
0–500; effective overlap is capped at half the parent size.
Sentence/word boundaries are preferred when possible; long uninterrupted text
is split at the bound. Offsets refer to normalized extracted text, and every
child is an exact substring of its parent. Parent text and its checksum are
stored in `parents.jsonl`; children, their parent IDs, checksums and offsets are
stored in the adjacent `chunks.jsonl`.
Normalized pages are joined with two newlines before splitting. Both levels
carry page-offset maps; parents and children may cross page boundaries.
The v2 and v3 parent checksum binds text and page mapping together. Source PDF pages
remain one-based even when empty pages are skipped.

BM25 and embeddings index only children. RRF and optional reranking operate on
child candidates. Final diversity selection counts distinct parents toward the
paper quota and output limit, retaining the best child and sibling hit IDs for
each parent. Flat chunks retain the original per-chunk quota. Final hits receive
their validated parent context in memory;
the answering/overview layer deduplicates parent IDs before applying
`ContextBudget`. If a parent exceeds the budget, its selected window is anchored
on the highest-ranked child. Other child matches are retained as provenance,
not a promise that all their text fits in the context window.

Selected parent context is split into trusted evidence spans. A citation's
`chunk_id` identifies the parent, its `matched_child_ids` identify retrieval
matches, and its excerpt comes from the parent on the cited page. Returned
search results still identify children. The same expansion applies to both
grounded answers and literature reviews.
There is no default per-context character cap. Grounded answers retain their
14,000-character total budget and maximum 10 contexts; literature reviews retain
their existing `chunks_per_paper * 1000` total budget. These budgets can still
truncate a parent. Page-local evidence spans are citation units, not independent
retrieval chunks or a replacement for the total context budget.
Because allocation remains sequential, larger parents may exhaust the total
budget before every requested paper is represented. No fair-share budgeting is
introduced by this alignment.

`--chunking legacy` retains the old paragraph-based splitter with a target of
1,400 characters and 180-character overlap. Old flat indexes remain readable
without a parent sidecar. Missing or inconsistent hierarchical sidecars fail
closed; update both files offline and restart services after replacing indexes.
Old page-local v1 parent indexes remain readable, but applying the new policy
requires re-ingestion and rebuilding embeddings into a fresh Qdrant collection.

## WeKnora alignment reference

The policy follows Tencent/WeKnora commit
`e3fb2335bf3f8cadd32142380c60b2677a27bf99`:
- `internal/infrastructure/chunker/strategy.go`, `DeriveParentChildConfigs`:
  parent 4096, child 384, inherited parent overlap, child overlap size / 5.
- `config/config.yaml`: backend shared overlap default 50. The frontend can
  initialize a knowledge base with a different overlap; 50 is not a universal
  UI default. This project exposes the shared setting through the ingestion CLI.
- `internal/application/service/knowledge_process.go`: split parsed document
  content, not mandatory PDF-page units; index children rather than parents.
- `internal/modelcontext/model_output.go`: knowledge context has no fixed
  1400-character cap.

## Structure-aware parent and child splitting (v3)

The Python implementation adapts the heuristic tier in Tencent/WeKnora
`a67ae905fea9e95b9068ead3334a2ddebcfd344d` under
`internal/infrastructure/chunker/` (heuristic_splitter.go, strategy.go,
patterns.go, validator.go and splitter.go). See [license](../licenses/WeKnora-MIT.txt).
Both PyMuPDF and optional DocReader feed the same splitter. The port uses
source offsets throughout and requires no Go service or LLM.

1. Detect bibliography regions across pages and split recognized numbered
   entries. Keep unrecognized styles as text with a nullable number.
   Explicit appendix headings end the bibliography. A bibliographic mention
   alone does not establish experimental use.
2. Use the same table detector for scoped PDF lookup and chunk construction.
   Keep table captions, numbered rows and supported continuation headings.
   Preserve fenced code, display math and pipe tables as separate regions.
3. Track headings and split within each region at both levels. Prefer row
   boundaries for tables, then fall back to smaller units for oversized rows.
   Align overlap to nearby boundaries within a region only. A section, table
   or reference boundary can reduce overlap to zero. Validate coverage and
   sizes and fall back to bounded windows if the heuristic split fails.
4. Both levels carry `chunk_type`, `section_path`, `page_start`, `page_end`,
   `chunking_version`, `chunking_strategy` and optional `reference_number`,
   `table_number`, `figure_number`, `caption`. Search labels can enrich
   BM25, embedding and rerank inputs. Citation offsets refer to unprefixed text.

PDF extraction order still limits row and column reconstruction. Unlabelled
continuations, image-only tables and complex formulas need visual verification.

## Audit and rollout

Run `.venv/bin/python scripts/audit_structure.py` against the managed library.
Use `--export artifacts/preview/structure-v3-run2` with a new directory for
offline JSONL. The audit checks normalized text coverage and page maps for
every ready document and checks named LiDAR fixtures when present.
It neither publishes an index nor calls a model.

For an existing managed installation, follow [backup and restart steps](backend-operations.md).
Restart services with the new code and use document rebuild for existing
papers. A restart alone leaves saved chunks unchanged. Rebuilding can incur
embedding charges. Keep the corresponding old collection and snapshots for
rollback. Never replace the managed JSONL files with offline previews.

When changing chunk size or overlap, rerun ingestion and the same benchmark.
Do not compare metrics from indexes built with different manifests without
recording the index configuration in the report.
