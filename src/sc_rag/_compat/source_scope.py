"""Compatibility import for sc_rag.qa.source_scope."""

import sys

from sc_rag.qa import source_scope as _implementation

sys.modules[__name__] = _implementation
