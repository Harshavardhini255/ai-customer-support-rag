"""End-to-end RAG orchestration: retrieve context -> generate grounded answer (Phase 5)."""

from pathlib import Path
from typing import Any

from app.llm_service import generate_answer
from app.retrieval import retrieve_relevant_chunks
from app.vector_store import DEFAULT_PERSIST_DIR

NO_CONTEXT_MESSAGE = (
    "I'm sorry, that information is not available in our current knowledge base."
)


def answer_customer_question(
    question: str,
    top_k: int = 3,
    collection: Any = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
) -> dict[str, Any]:
    """Answer a customer question using retrieved ChromaDB context and local Ollama."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    cleaned_question = question.strip()

    try:
        chunks = retrieve_relevant_chunks(
            question=cleaned_question,
            top_k=top_k,
            collection=collection,
            persist_directory=persist_directory,
        )
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to retrieve relevant chunks: {exc}") from exc

    if not chunks:
        return {
            "question": cleaned_question,
            "answer": NO_CONTEXT_MESSAGE,
            "retrieved_sources": [],
            "number_of_chunks_used": 0,
        }

    context_parts: list[str] = []
    retrieved_sources: list[dict[str, Any]] = []

    for idx, item in enumerate(chunks, start=1):
        text = str(item.get("text", "")).strip()
        metadata = item.get("metadata", {}) or {}
        if text:
            source_name = metadata.get("source", "unknown")
            context_parts.append(f"[Source {idx}: {source_name}]\n{text}")
            retrieved_sources.append(metadata)

    if not context_parts:
        return {
            "question": cleaned_question,
            "answer": NO_CONTEXT_MESSAGE,
            "retrieved_sources": [],
            "number_of_chunks_used": 0,
        }

    context_str = "\n\n".join(context_parts)
    answer = generate_answer(question=cleaned_question, context=context_str)

    return {
        "question": cleaned_question,
        "answer": answer,
        "retrieved_sources": retrieved_sources,
        "number_of_chunks_used": len(context_parts),
    }
