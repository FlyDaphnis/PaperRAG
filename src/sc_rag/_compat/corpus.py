"""Compatibility entry point for sc_rag.ingestion.publication."""

import sys

from sc_rag.ingestion import publication as _implementation

sys.modules[__name__] = _implementation
