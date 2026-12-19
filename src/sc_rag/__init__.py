"""PaperRAG: evidence-grounded question answering over a local paper library."""

from pathlib import Path

__version__ = "0.1.0"

# Resolve legacy imports and python -m commands lazily, after the real modules.
__path__.append(str(Path(__file__).with_name("_compat")))
