"""Unit tests for Phase 5 Ollama LLM service (with mocked HTTP requests)."""

import unittest
from unittest.mock import MagicMock, patch
import requests

from app.llm_service import generate_answer


class TestLLMService(unittest.TestCase):
    """Tests for generate_answer."""

    @patch("app.llm_service.requests.post")
    def test_successful_ollama_response(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {
                "role": "assistant",
                "content": "Yes, you can return eligible unused products within 7 days.",
            }
        }
        mock_post.return_value = mock_response

        answer = generate_answer(
            question="Can I return my product after 5 days?",
            context="1. Customers can return eligible products within 7 days.",
        )

        self.assertEqual(
            answer,
            "Yes, you can return eligible unused products within 7 days.",
        )
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["json"]["model"], "llama3.2:3b")
        self.assertFalse(kwargs["json"]["stream"])

    @patch(
        "app.llm_service.requests.post",
        side_effect=requests.exceptions.ConnectionError("refused"),
    )
    def test_connection_failure_raises_connection_error(self, _mock_post: MagicMock) -> None:
        with self.assertRaises(ConnectionError):
            generate_answer("Can I return it?", "Return within 7 days.")

    @patch("app.llm_service.requests.post")
    def test_http_error_raises_runtime_error(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("500 Server Error")
        mock_post.return_value = mock_response

        with self.assertRaises(RuntimeError):
            generate_answer("Can I return it?", "Return within 7 days.")

    def test_invalid_or_empty_question_raises_value_error(self) -> None:
        for bad_q in ["", "   ", None, 42]:
            with self.subTest(bad_q=bad_q):
                with self.assertRaises(ValueError):
                    generate_answer(bad_q, "Some context")  # type: ignore[arg-type]

    def test_empty_context_raises_value_error(self) -> None:
        for bad_ctx in ["", "   ", None]:
            with self.subTest(bad_ctx=bad_ctx):
                with self.assertRaises(ValueError):
                    generate_answer("Valid question?", bad_ctx)  # type: ignore[arg-type]

    @patch("app.llm_service.requests.post")
    def test_missing_response_content_raises_value_error(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"message": {"content": "   "}}
        mock_post.return_value = mock_response

        with self.assertRaises(ValueError):
            generate_answer("Can I return it?", "Return within 7 days.")

    @patch("app.llm_service.requests.post")
    def test_regression_five_days_within_seven_day_window(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {
                "role": "assistant",
                "content": (
                    "Yes, 5 days is within our 7-day return window. "
                    "Eligible products must be unused and in original packaging."
                ),
            }
        }
        mock_post.return_value = mock_response

        question = "Can I return my product after 5 days?"
        context = (
            "Customers can return eligible products within 7 days. "
            "Products must be unused and in original packaging."
        )
        answer = generate_answer(question=question, context=context)

        self.assertIn("5 days", answer)
        self.assertIn("7-day", answer)
        self.assertIn("unused", answer)
        self.assertIn("original packaging", answer)

        _, kwargs = mock_post.call_args
        system_msg = kwargs["json"]["messages"][0]["content"]
        self.assertIn("Carefully compare all numbers, dates, timeframes, and conditions", system_msg)
        self.assertIn("Never contradict the source document", system_msg)
        self.assertEqual(kwargs["json"]["options"], {"temperature": 0.0})


if __name__ == "__main__":
    unittest.main()
