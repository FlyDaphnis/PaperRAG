"""Compatibility entry point for sc_rag.ingestion.parsers."""

import sys

from sc_rag.ingestion import parsers as _implementation

sys.modules[__name__] = _implementation
