"""Compatibility exports for the evidence loop and its original helpers."""

import time

from sc_rag.agent.assessment import ASSESS, Coverage, Fact, Need
from sc_rag.agent.grounding import EvidenceLoop
from sc_rag.agent.recovery import origin as _origin, window as _window
from sc_rag.agent.references import _links, _numbers, _terms
