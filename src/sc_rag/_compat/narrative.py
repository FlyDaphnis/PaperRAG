"""Compatibility import for sc_rag.qa.narrative."""

import sys

from sc_rag.qa import narrative as _implementation

sys.modules[__name__] = _implementation
