"""Keep the new benchmark and credentials separate from earlier runs."""
from pathlib import Path
import sys
import os
os.environ["SC_RAG_LANGFUSE_ENABLED"] = "false"
OLD = Path('scripts/blind60')
sys.path.insert(0, str(OLD))
import corpus, platform_b
DATA = corpus.DATA = Path("data/eval/lidar-holdout60")
OUT = corpus.OUT = platform_b.ROOT = Path("reports/lidar-holdout60")
platform_b.LOCAL = OUT / ".local"
platform_b.STATE = platform_b.LOCAL / "weknora.json"

