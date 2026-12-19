"""Compatibility import for sc_rag.tools.access."""

import sys

from sc_rag.tools import access as _implementation

sys.modules[__name__] = _implementation
