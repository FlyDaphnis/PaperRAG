"""Compatibility import for sc_rag.services.runtime."""

import sys

from sc_rag.services import runtime as _implementation

sys.modules[__name__] = _implementation
