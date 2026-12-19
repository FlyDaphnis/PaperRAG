import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from qdrant_client import QdrantClient

from sc_rag.models import Chunk


SCRIPT = Path(__file__).parents[1] / "scripts" / "build_qdrant_index.py"
SPEC = importlib.util.spec_from_file_location("build_qdrant_index", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class QdrantCliTests(unittest.TestCase):
    def test_cli_builds_persistent_index_and_reports_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chunks = root / "chunks.jsonl"
            chunk = Chunk(chunk_id="a", paper_id="p", alias="P", title="Paper", page=1, text="Evidence")
            chunks.write_text(chunk.model_dump_json() + "\n")
            client = QdrantClient(path=str(root / "db"))
            with patch.object(MODULE, "QdrantClient", return_value=client):
                with patch.object(MODULE, "create_embedder") as factory:
                    factory.return_value.model_name = "fixture"
                    factory.return_value.encode.return_value = np.asarray([[1.0, 0.0]])
                    with patch("sys.argv", ["build_qdrant_index", "--chunks", str(chunks), "--collection", "test"]):
                        output = io.StringIO()
                        with redirect_stdout(output):
                            MODULE.main()
                        report = json.loads(output.getvalue())
                        self.assertEqual(report["vector_size"], 2)
                        self.assertEqual(report["chunk_count"], 1)
            reopened = QdrantClient(path=str(root / "db"))
            try:
                self.assertEqual(reopened.count("test", exact=True).count, 1)
            finally:
                reopened.close()
