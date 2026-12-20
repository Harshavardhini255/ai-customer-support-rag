"""Semantic retrieval pipeline: question -> embedding -> ChromaDB search (Phase 4)."""

from pathlib import Path
from typing import Any

from app.embedding_service import generate_embeddings
from app.vector_store import DEFAULT_PERSIST_DIR, create_collection, search_documents


def retrieve_relevant_chunks(
    question: str,
    top_k: int = 3,
    collection: Any = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
) -> list[dict[str, Any]]:
    """Find the most relevant stored document chunks for a customer question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    target_collection = (
        collection
        if collection is not None
        else create_collection(persist_directory=persist_directory)
    )

    if target_collection.count() == 0:
        return []

    query_embedding = generate_embeddings([question.strip()])[0]
    return search_documents(
        query_embedding=query_embedding,
        top_k=top_k,
        collection=target_collection,
    )
