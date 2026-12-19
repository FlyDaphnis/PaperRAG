"""Compatibility import for sc_rag.workers.dispatch."""

import sys

from .workers import dispatch as _implementation

sys.modules[__name__] = _implementation
