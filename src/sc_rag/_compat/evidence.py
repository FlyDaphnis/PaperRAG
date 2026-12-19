"""Compatibility import for sc_rag.qa.evidence."""

import sys

from sc_rag.qa import evidence as _implementation

sys.modules[__name__] = _implementation
