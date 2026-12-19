import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import evaluate_phase1


class EvaluationTests(unittest.TestCase):
    def test_qdrant_stage_does_not_load_numpy_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunks.jsonl"
            path.write_text('{"chunk_id":"a","paper_id":"a","alias":"a","title":"a","page":1,"text":"alpha"}\n')
            args = evaluate_phase1.build_parser().parse_args([
                "--stages", "qdrant_hybrid", "--qdrant-url", "http://localhost:6333",
                "--qdrant-collection", "test", "--chunks", str(path), "--candidate-k", "7"])
            with patch.object(evaluate_phase1, "build_qdrant_hybrid_retriever") as builder:
                with patch.object(evaluate_phase1.DenseIndex, "from_artifacts") as numpy_loader:
                    result = evaluate_phase1.build_retrievers(args)
                    self.assertIn("qdrant_hybrid", result)
                    self.assertEqual(result["qdrant_hybrid"].candidate_k, 7)
                    numpy_loader.assert_not_called()
                    self.assertEqual(builder.call_args.kwargs["collection_name"], "test")
