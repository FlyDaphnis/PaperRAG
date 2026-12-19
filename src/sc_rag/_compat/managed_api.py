"""Compatibility import for sc_rag.api.managed."""

import sys

from sc_rag.api import managed as _implementation

sys.modules[__name__] = _implementation
