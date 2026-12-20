"""Unit tests for Phase 4 semantic retrieval pipeline."""

import gc
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.retrieval import retrieve_relevant_chunks
from app.vector_store import add_documents, create_collection


class TestRetrieval(unittest.TestCase):
    """Tests for retrieve_relevant_chunks."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.persist_dir = Path(self.temp_dir.name) / "chroma_db"
        self.collection = create_collection(persist_directory=self.persist_dir)

    def tearDown(self) -> None:
        self.collection = None
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except PermissionError:
            pass

    @patch("app.retrieval.generate_embeddings", return_value=[[0.95, 0.05, 0.0]])
    def test_successful_retrieval(self, _mock_embed) -> None:
        chunks = [
            "Customers can return eligible products within 7 days.",
            "Refunds are processed within 5 business days after approval.",
        ]
        embeddings = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
        metadatas = [
            {"source": "return_policy.pdf", "doc_id": "return_policy.pdf", "chunk_index": 0},
            {"source": "return_policy.pdf", "doc_id": "return_policy.pdf", "chunk_index": 1},
        ]
        add_documents(chunks, embeddings, metadatas, collection=self.collection)

        results = retrieve_relevant_chunks(
            "Can I return a product after 5 days?",
            top_k=1,
            collection=self.collection,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], chunks[0])
        self.assertEqual(results[0]["metadata"]["source"], "return_policy.pdf")
        self.assertIn("distance", results[0])

    def test_empty_collection_returns_empty_list(self) -> None:
        results = retrieve_relevant_chunks(
            "Can I return a product after 5 days?",
            top_k=3,
            collection=self.collection,
        )
        self.assertEqual(results, [])

    def test_invalid_question_raises_value_error(self) -> None:
        for bad_question in ["", "   ", None, 123]:
            with self.subTest(bad_question=bad_question):
                with self.assertRaises(ValueError):
                    retrieve_relevant_chunks(
                        bad_question,  # type: ignore[arg-type]
                        collection=self.collection,
                    )

    def test_invalid_top_k_raises_value_error(self) -> None:
        for bad_k in [0, -1, "3", True]:
            with self.subTest(bad_k=bad_k):
                with self.assertRaises(ValueError):
                    retrieve_relevant_chunks(
                        "Can I return a product?",
                        top_k=bad_k,  # type: ignore[arg-type]
                        collection=self.collection,
                    )


if __name__ == "__main__":
    unittest.main()
