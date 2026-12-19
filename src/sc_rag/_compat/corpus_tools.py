"""Compatibility import for sc_rag.tools.corpus."""

import sys

from sc_rag.tools import corpus as _implementation

sys.modules[__name__] = _implementation
