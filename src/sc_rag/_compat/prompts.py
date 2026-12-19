"""Compatibility import for sc_rag.qa.prompts."""

import sys

from sc_rag.qa import prompts as _implementation

sys.modules[__name__] = _implementation
