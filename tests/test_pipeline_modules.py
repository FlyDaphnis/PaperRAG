"""Guard legacy imports and the boundary between indexing and online search."""

from importlib import import_module
import subprocess
import sys

import pytest


@pytest.mark.parametrize("legacy, current, symbol", [
    ("search", "retrieval.bm25", "BM25Index"),
    ("dense", "retrieval.dense", "DenseIndex"),
    ("dense", "retrieval.embeddings", "OpenAICompatibleEmbedder"),
    ("hybrid", "retrieval.hybrid", "HybridRetriever"),
    ("hybrid", "retrieval.fusion", "reciprocal_rank_fusion"),
    ("hybrid", "retrieval.rerank", "CrossEncoderReranker"),
    ("rerank", "retrieval.rerank", "DashScopeReranker"),
    ("retrieval_helpers", "retrieval.diversity", "mmr_order"),
    ("retrieval_helpers", "retrieval.context", "merge_parents"),
    ("qdrant_store", "retrieval.qdrant_store", "QdrantDenseIndex"),
    ("corpus", "ingestion.publication", "CorpusService"),
    ("ingest", "ingestion.manifest", "iter_parent_child_chunks"),
    ("parent_child", "ingestion.parent_child", "build_document_chunks"),
    ("parent_child", "ingestion.pages", "slice_pages"),
    ("parent_child", "ingestion.validation", "load_parents"),
    ("parsers", "ingestion.parsers", "parse_pdf"),
    ("structure", "ingestion.structure", "split"),
    ("table_regions", "ingestion.table_regions", "table_regions"),
    ("bibliography", "ingestion.bibliography", "bibliography_regions"),
    ("documents", "services.documents", "DocumentService"),
    ("managed_api", "api.managed", "get_database"),
    ("runtime", "services.runtime", "build_answer_service"),
    ("grounding_loop", "agent.grounding", "EvidenceLoop"),
    ("evidence", "qa.evidence", "plan_evidence"),
    ("prompts", "qa.prompts", "build_user_prompt"),
    ("validation", "qa.validation", "validation_issue"),
    ("narrative", "qa.narrative", "AnswerDeltaDecoder"),
    ("source_scope", "qa.source_scope", "resolve_scope"),
    ("corpus_access", "tools.access", "run_corpus_request"),
    ("corpus_tools", "tools.corpus", "CorpusTools"),
    ("corpus_report", "tools.report", "build_report"),
])
def test_legacy_imports_resolve_to_same_implementation(legacy, current, symbol):
    old = import_module("sc_rag." + legacy)
    new = import_module("sc_rag." + current)
    assert getattr(old, symbol) is getattr(new, symbol)


@pytest.mark.parametrize("module, option", [
    ("ingest", "--manifest"),
    ("search", "--index"),
    ("dense", "--chunks"),
    ("hybrid", "--chunks"),
])
def test_legacy_command_line_entry_point(module, option):
    result = subprocess.run(
        [sys.executable, "-m", "sc_rag." + module, "--help"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    assert option in result.stdout


def test_primary_imports_do_not_depend_on_legacy_modules():
    subprocess.run(
        [sys.executable, "-c", """
from pathlib import Path
import sys
import sc_rag

assert not any(name.startswith("sc_rag.") for name in sys.modules)
from sc_rag import api
from sc_rag.agent import exploration
from sc_rag.tools import access
from sc_rag.workers import execution

compat = Path(sc_rag.__file__).parent / "_compat"
legacy_names = {"sc_rag." + path.stem for path in compat.glob("*.py")}
assert "sc_rag.search" in legacy_names
assert not legacy_names.intersection(sys.modules)
"""],
        check=True, timeout=15,
    )


def test_local_bm25_and_chunking_do_not_load_external_services():
    subprocess.run(
        [sys.executable, "-c", """
import sys
from sc_rag.retrieval.bm25 import BM25Index
from sc_rag.ingestion.parent_child import build_document_chunks

parents, chunks = build_document_chunks([(1, "Local calibration experiment")], "id", "A", "Paper")
index = BM25Index(chunks, parents={parent.parent_id: parent for parent in parents})
assert index.search("calibration").hits
assert not {"qdrant_client", "sentence_transformers", "sc_rag.ingestion.publication"} & sys.modules.keys()
"""],
        check=True, timeout=15,
    )
