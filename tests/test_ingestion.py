"""Unit tests for Phase 4 document ingestion pipeline."""

import gc
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.ingestion import ingest_pdf
from app.vector_store import create_collection

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF = PROJECT_ROOT / "sample_docs" / "return_policy.pdf"


def _fake_embeddings(texts: list[str]) -> list[list[float]]:
    """Return deterministic 3D vectors without loading the embedding model."""
    return [[float(i + 1), 0.5, 0.25] for i in range(len(texts))]


class TestIngestion(unittest.TestCase):
    """Tests for ingest_pdf."""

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

    @patch("app.ingestion.generate_embeddings", side_effect=_fake_embeddings)
    def test_successful_pdf_ingestion_and_metadata(self, _mock_embed) -> None:
        summary = ingest_pdf(
            SAMPLE_PDF,
            chunk_size=100,
            overlap=20,
            collection=self.collection,
        )

        self.assertEqual(summary["filename"], "return_policy.pdf")
        self.assertEqual(summary["status"], "success")
        self.assertGreater(summary["total_chunks"], 1)
        self.assertEqual(self.collection.count(), summary["total_chunks"])

        stored = self.collection.get(include=["metadatas", "documents"])
        self.assertEqual(len(stored["metadatas"]), summary["total_chunks"])
        for meta in stored["metadatas"]:
            self.assertEqual(meta["source"], "return_policy.pdf")
            self.assertEqual(meta["doc_id"], "return_policy.pdf")
            self.assertIn("chunk_index", meta)

    @patch("app.ingestion.generate_embeddings", side_effect=_fake_embeddings)
    def test_duplicate_ingestion_replaces_previous_chunks(self, _mock_embed) -> None:
        first_summary = ingest_pdf(
            SAMPLE_PDF,
            chunk_size=100,
            overlap=20,
            collection=self.collection,
        )
        second_summary = ingest_pdf(
            SAMPLE_PDF,
            chunk_size=100,
            overlap=20,
            collection=self.collection,
        )

        self.assertEqual(first_summary["total_chunks"], second_summary["total_chunks"])
        self.assertEqual(self.collection.count(), second_summary["total_chunks"])

    def test_missing_pdf_raises_file_not_found(self) -> None:
        missing_pdf = PROJECT_ROOT / "sample_docs" / "missing_file.pdf"
        with self.assertRaises(FileNotFoundError):
            ingest_pdf(missing_pdf, collection=self.collection)

    def test_invalid_pdf_raises_value_error(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(b"Not a real PDF")
            tmp_path = Path(tmp.name)

        try:
            with self.assertRaises(ValueError):
                ingest_pdf(tmp_path, collection=self.collection)
        finally:
            tmp_path.unlink(missing_ok=True)

    @patch("app.ingestion.extract_text_from_pdf", return_value="   ")
    def test_empty_pdf_raises_value_error(self, _mock_extract) -> None:
        with self.assertRaises(ValueError):
            ingest_pdf(SAMPLE_PDF, collection=self.collection)


if __name__ == "__main__":
    unittest.main()
