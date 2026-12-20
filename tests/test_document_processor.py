"""Unit tests for Phase 2 PDF extraction and text chunking."""

from pathlib import Path
import tempfile
import unittest

from app.document_processor import chunk_text, extract_text_from_pdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF = PROJECT_ROOT / "sample_docs" / "return_policy.pdf"


class TestDocumentProcessor(unittest.TestCase):
    """Tests for extract_text_from_pdf and chunk_text."""

    def test_extract_text_from_sample_pdf(self) -> None:
        text = extract_text_from_pdf(SAMPLE_PDF)
        self.assertIn("RETURN POLICY", text)
        self.assertIn("7 days", text)
        self.assertIn("original packaging", text)
        self.assertIn("5 business days", text)

    def test_missing_pdf_raises_file_not_found(self) -> None:
        missing_path = PROJECT_ROOT / "sample_docs" / "does_not_exist.pdf"
        with self.assertRaises(FileNotFoundError):
            extract_text_from_pdf(missing_path)

    def test_invalid_pdf_raises_value_error(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(b"This is not a valid PDF file.")
            tmp_path = Path(tmp.name)

        try:
            with self.assertRaises(ValueError):
                extract_text_from_pdf(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_chunk_long_text(self) -> None:
        text = " ".join(f"word{i}" for i in range(200))
        chunks = chunk_text(text, chunk_size=120, overlap=20)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk)
            self.assertLessEqual(len(chunk), 120)

    def test_chunk_overlap_preserves_shared_context(self) -> None:
        text = " ".join(f"token{i}" for i in range(60))
        chunks = chunk_text(text, chunk_size=80, overlap=25)

        self.assertGreater(len(chunks), 1)
        first_words = set(chunks[0].split())
        second_words = set(chunks[1].split())
        self.assertTrue(first_words & second_words)

    def test_empty_text_returns_empty_list(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\t  "), [])

    def test_invalid_chunk_parameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_size=0, overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_size=-10, overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_size=50, overlap=-1)
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_size=50, overlap=50)
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_size=50, overlap=60)


if __name__ == "__main__":
    unittest.main()
