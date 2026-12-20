"""Unit tests for Phase 3 ChromaDB vector store."""

import gc
from pathlib import Path
import tempfile
import unittest

from app.vector_store import (
    DEFAULT_COLLECTION_NAME,
    add_documents,
    create_collection,
    search_documents,
)


class TestVectorStore(unittest.TestCase):
    """Tests for create_collection, add_documents, and search_documents."""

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

    def test_create_collection_name(self) -> None:
        self.assertEqual(self.collection.name, DEFAULT_COLLECTION_NAME)
        self.assertTrue(self.persist_dir.exists())

    def test_add_and_search_documents(self) -> None:
        chunks = [
            "Customers can return eligible products within 7 days.",
            "Refunds are processed within 5 business days after approval.",
        ]
        embeddings = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
        metadatas = [
            {"source": "return_policy.pdf", "chunk_index": 0},
            {"source": "return_policy.pdf", "chunk_index": 1},
        ]

        doc_ids = add_documents(
            chunks=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            collection=self.collection,
        )
        self.assertEqual(len(doc_ids), 2)
        self.assertEqual(len(set(doc_ids)), 2)
        self.assertEqual(self.collection.count(), 2)

        results = search_documents(
            query_embedding=[0.95, 0.05, 0.0],
            top_k=1,
            collection=self.collection,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], chunks[0])
        self.assertEqual(results[0]["metadata"]["chunk_index"], 0)

    def test_search_empty_collection_returns_empty_list(self) -> None:
        results = search_documents(
            query_embedding=[0.1, 0.2, 0.3],
            top_k=3,
            collection=self.collection,
        )
        self.assertEqual(results, [])

    def test_add_documents_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            add_documents([], [], [], collection=self.collection)
        with self.assertRaises(ValueError):
            add_documents(["chunk"], [[0.1, 0.2]], [], collection=self.collection)
        with self.assertRaises(ValueError):
            add_documents(["chunk"], [[0.1, 0.2]], [{}], collection=self.collection)
        with self.assertRaises(ValueError):
            add_documents(["   "], [[0.1, 0.2]], [{"source": "a"}], collection=self.collection)

    def test_search_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            search_documents([], top_k=3, collection=self.collection)
        with self.assertRaises(ValueError):
            search_documents([0.1, 0.2], top_k=0, collection=self.collection)
        with self.assertRaises(ValueError):
            search_documents([0.1, 0.2], top_k=-2, collection=self.collection)


if __name__ == "__main__":
    unittest.main()
