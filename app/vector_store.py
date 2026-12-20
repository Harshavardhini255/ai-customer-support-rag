"""Persistent local ChromaDB vector store for document chunks (Phase 3)."""

from pathlib import Path
from typing import Any
import uuid
import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "data" / "chroma_db"
DEFAULT_COLLECTION_NAME = "customer_support_docs"


def create_collection(
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Any:
    """Create or retrieve a persistent ChromaDB collection."""
    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_path))
    return client.get_or_create_collection(name=collection_name)


def add_documents(
    chunks: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict[str, Any]],
    collection: Any = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
) -> list[str]:
    """Store text chunks, their embeddings, and metadata in ChromaDB.

    Returns:
        List of generated unique document IDs.
    """
    if not isinstance(chunks, list) or len(chunks) == 0:
        raise ValueError("chunks must be a non-empty list of strings.")
    if not isinstance(embeddings, list) or len(embeddings) != len(chunks):
        raise ValueError("embeddings must be a list with the same length as chunks.")
    if not isinstance(metadatas, list) or len(metadatas) != len(chunks):
        raise ValueError("metadatas must be a list with the same length as chunks.")

    for idx, (chunk, embedding, metadata) in enumerate(zip(chunks, embeddings, metadatas)):
        if not isinstance(chunk, str) or not chunk.strip():
            raise ValueError(f"Chunk at index {idx} must be a non-empty string.")
        if not isinstance(embedding, list) or len(embedding) == 0 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in embedding
        ):
            raise ValueError(f"Embedding at index {idx} must be a non-empty list of numbers.")
        if not isinstance(metadata, dict) or len(metadata) == 0:
            raise ValueError(f"Metadata at index {idx} must be a non-empty dictionary.")

    target_collection = (
        collection
        if collection is not None
        else create_collection(persist_directory=persist_directory)
    )

    doc_ids = [f"doc_{uuid.uuid4().hex}" for _ in chunks]
    target_collection.add(
        ids=doc_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return doc_ids


def search_documents(
    query_embedding: list[float],
    top_k: int = 3,
    collection: Any = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
) -> list[dict[str, Any]]:
    """Search ChromaDB for the top_k most similar document chunks."""
    if (
        not isinstance(query_embedding, list)
        or len(query_embedding) == 0
        or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in query_embedding
        )
    ):
        raise ValueError("query_embedding must be a non-empty list of numbers.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    target_collection = (
        collection
        if collection is not None
        else create_collection(persist_directory=persist_directory)
    )

    doc_count = target_collection.count()
    if doc_count == 0:
        return []

    n_results = min(top_k, doc_count)
    results = target_collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches: list[dict[str, Any]] = []
    for doc_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        matches.append(
            {
                "id": doc_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
            }
        )
    return matches
