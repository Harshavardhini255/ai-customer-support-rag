"""Unit tests for Phase 6 FastAPI endpoints."""

import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app


class TestAPI(unittest.TestCase):
    """Tests for GET /health, POST /chat, and POST /ingest."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_get_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["service"], "ai-customer-support-rag")

    @patch("app.main.answer_customer_question")
    def test_post_chat_valid_question(self, mock_rag: MagicMock) -> None:
        mock_rag.return_value = {
            "question": "Can I return my product after 5 days?",
            "answer": "Yes, eligible products can be returned within 7 days.",
            "retrieved_sources": [{"source": "return_policy.pdf", "chunk_index": 0}],
            "number_of_chunks_used": 1,
        }

        response = self.client.post(
            "/chat",
            json={"question": "Can I return my product after 5 days?", "top_k": 3},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["question"], "Can I return my product after 5 days?")
        self.assertIn("7 days", data["answer"])
        self.assertEqual(data["number_of_chunks_used"], 1)
        self.assertEqual(data["retrieved_sources"][0]["source"], "return_policy.pdf")
        mock_rag.assert_called_once_with(
            question="Can I return my product after 5 days?",
            top_k=3,
        )

    def test_post_chat_empty_or_invalid_question(self) -> None:
        empty_resp = self.client.post("/chat", json={"question": "   ", "top_k": 3})
        self.assertEqual(empty_resp.status_code, 422)

        missing_resp = self.client.post("/chat", json={"top_k": 3})
        self.assertEqual(missing_resp.status_code, 422)

        bad_top_k_resp = self.client.post("/chat", json={"question": "Hi?", "top_k": 0})
        self.assertEqual(bad_top_k_resp.status_code, 422)

    @patch("app.main.ingest_pdf")
    def test_post_ingest_valid_pdf(self, mock_ingest: MagicMock) -> None:
        mock_ingest.return_value = {
            "filename": "return_policy.pdf",
            "doc_id": "return_policy.pdf",
            "total_chunks": 1,
            "status": "success",
            "document_ids": ["doc_123"],
        }

        response = self.client.post(
            "/ingest",
            files={"file": ("return_policy.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["filename"], "return_policy.pdf")
        self.assertEqual(data["total_chunks"], 1)
        self.assertEqual(data["status"], "success")
        mock_ingest.assert_called_once()

    def test_post_ingest_invalid_file_type(self) -> None:
        response = self.client.post(
            "/ingest",
            files={"file": ("notes.txt", b"plain text", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Only PDF files", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
