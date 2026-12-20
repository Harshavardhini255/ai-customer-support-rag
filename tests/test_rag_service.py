"""Unit tests for Phase 5 end-to-end RAG service."""

import unittest
from unittest.mock import MagicMock, patch

from app.rag_service import NO_CONTEXT_MESSAGE, answer_customer_question


class TestRAGService(unittest.TestCase):
    """Tests for answer_customer_question."""

    @patch("app.rag_service.generate_answer")
    @patch("app.rag_service.retrieve_relevant_chunks")
    def test_successful_end_to_end_answering(
        self,
        mock_retrieve: MagicMock,
        mock_generate: MagicMock,
    ) -> None:
        mock_retrieve.return_value = [
            {
                "id": "doc_1",
                "text": "1. Customers can return eligible products within 7 days.",
                "metadata": {"source": "return_policy.pdf", "chunk_index": 0},
                "distance": 0.25,
            },
            {
                "id": "doc_2",
                "text": "2. Products must be unused and in original packaging.",
                "metadata": {"source": "return_policy.pdf", "chunk_index": 1},
                "distance": 0.45,
            },
        ]
        mock_generate.return_value = (
            "Yes, you can return eligible products within 7 days if unused and in original packaging."
        )

        result = answer_customer_question("Can I return my product after 5 days?", top_k=2)

        self.assertEqual(result["question"], "Can I return my product after 5 days?")
        self.assertIn("7 days", result["answer"])
        self.assertEqual(result["number_of_chunks_used"], 2)
        self.assertEqual(len(result["retrieved_sources"]), 2)
        self.assertEqual(result["retrieved_sources"][0]["source"], "return_policy.pdf")
        mock_retrieve.assert_called_once()
        mock_generate.assert_called_once()

    @patch("app.rag_service.generate_answer")
    @patch("app.rag_service.retrieve_relevant_chunks", return_value=[])
    def test_no_retrieved_results_skips_llm(
        self,
        _mock_retrieve: MagicMock,
        mock_generate: MagicMock,
    ) -> None:
        result = answer_customer_question("What is your warranty policy?")

        self.assertEqual(result["answer"], NO_CONTEXT_MESSAGE)
        self.assertEqual(result["number_of_chunks_used"], 0)
        self.assertEqual(result["retrieved_sources"], [])
        mock_generate.assert_not_called()

    @patch(
        "app.rag_service.retrieve_relevant_chunks",
        side_effect=Exception("ChromaDB failure"),
    )
    def test_retrieval_error_raises_runtime_error(self, _mock_retrieve: MagicMock) -> None:
        with self.assertRaises(RuntimeError):
            answer_customer_question("Can I return my product?")

    def test_invalid_question_raises_value_error(self) -> None:
        for bad_q in ["", "   ", None, 123]:
            with self.subTest(bad_q=bad_q):
                with self.assertRaises(ValueError):
                    answer_customer_question(bad_q)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
