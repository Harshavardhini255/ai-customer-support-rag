"""Unit tests for Phase 3 embedding service (with mocked SentenceTransformer)."""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

import app.embedding_service as embedding_service


class TestEmbeddingService(unittest.TestCase):
    """Tests for generate_embeddings and model caching."""

    def setUp(self) -> None:
        embedding_service._cached_model = None

    def tearDown(self) -> None:
        embedding_service._cached_model = None

    @patch("app.embedding_service.SentenceTransformer")
    def test_generate_embeddings_format_and_dimensions(self, mock_st: MagicMock) -> None:
        fake_model = MagicMock()
        fake_model.encode.return_value = np.array(
            [
                [0.1] * 384,
                [0.2] * 384,
            ],
            dtype=np.float32,
        )
        mock_st.return_value = fake_model

        texts = ["Customers can return products within 7 days.", "Refunds take 5 days."]
        result = embedding_service.generate_embeddings(texts)

        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 384)
        self.assertIsInstance(result, list)
        self.assertIsInstance(result[0], list)
        self.assertIsInstance(result[0][0], float)
        mock_st.assert_called_once_with("all-MiniLM-L6-v2")
        fake_model.encode.assert_called_once_with(texts, convert_to_numpy=True)

    @patch("app.embedding_service.SentenceTransformer")
    def test_model_is_cached_across_calls(self, mock_st: MagicMock) -> None:
        fake_model = MagicMock()
        fake_model.encode.return_value = np.array([[0.5, 0.6]], dtype=np.float32)
        mock_st.return_value = fake_model

        embedding_service.generate_embeddings(["first query"])
        embedding_service.generate_embeddings(["second query"])

        mock_st.assert_called_once()

    def test_empty_and_invalid_inputs_raise_value_error(self) -> None:
        invalid_inputs = [
            [],
            None,
            "not a list",
            [""],
            ["   "],
            ["valid", ""],
            [123],
        ]
        for bad_input in invalid_inputs:
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(ValueError):
                    embedding_service.generate_embeddings(bad_input)  # type: ignore[arg-type]

    @patch("app.embedding_service.SentenceTransformer", side_effect=OSError("offline"))
    def test_model_load_failure_raises_runtime_error(self, _mock_st: MagicMock) -> None:
        with self.assertRaises(RuntimeError):
            embedding_service.generate_embeddings(["hello"])


if __name__ == "__main__":
    unittest.main()
