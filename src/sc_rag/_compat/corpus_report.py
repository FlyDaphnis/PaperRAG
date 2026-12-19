"""Compatibility import for sc_rag.tools.report."""

import sys

from sc_rag.tools import report as _implementation

sys.modules[__name__] = _implementation
