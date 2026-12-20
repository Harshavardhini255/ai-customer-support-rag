"""Unit tests for Phase 1 health check."""

import unittest
from app.main import health_check


class TestHealthCheck(unittest.TestCase):
    """Tests for the application health_check function."""

    def test_health_check_returns_ok(self) -> None:
        result = health_check()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["service"], "ai-customer-support-rag")
        self.assertIn("ollama_base_url", result)
        self.assertIn("ollama_model", result)


if __name__ == "__main__":
    unittest.main()
