"""Compatibility entry point for sc_rag.ingestion.structure."""

import sys

from sc_rag.ingestion import structure as _implementation

sys.modules[__name__] = _implementation
