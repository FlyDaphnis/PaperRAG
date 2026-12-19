"""Compatibility entry point for sc_rag.retrieval.qdrant_store."""

import sys

from sc_rag.retrieval import qdrant_store as _implementation

sys.modules[__name__] = _implementation
