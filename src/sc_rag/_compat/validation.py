"""Compatibility import for sc_rag.qa.validation."""

import sys

from sc_rag.qa import validation as _implementation

sys.modules[__name__] = _implementation
