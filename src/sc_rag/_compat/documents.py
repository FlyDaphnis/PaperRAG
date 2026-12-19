"""Compatibility import for sc_rag.services.documents."""

import sys

from sc_rag.services import documents as _implementation

sys.modules[__name__] = _implementation
