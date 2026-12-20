"""Local text embedding service using sentence-transformers (Phase 3)."""

from typing import Any
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
_cached_model: Any = None


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load and cache the local SentenceTransformer embedding model."""
    global _cached_model
    if _cached_model is None:
        try:
            _cached_model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}': {exc}"
            ) from exc
    return _cached_model


def generate_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[list[float]]:
    """Convert a list of text strings into numerical embedding vectors for ChromaDB.

    Args:
        texts: Non-empty list of non-empty text strings.
        model_name: HuggingFace/SentenceTransformers model name (local).

    Returns:
        A list of float lists (one embedding vector per input string).
    """
    if not isinstance(texts, list) or len(texts) == 0:
        raise ValueError("texts must be a non-empty list of strings.")

    for idx, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"All items in texts must be non-empty strings (invalid item at index {idx})."
            )

    model = get_embedding_model(model_name=model_name)

    try:
        raw_embeddings = model.encode(texts, convert_to_numpy=True)
        return [[float(value) for value in vector] for vector in raw_embeddings]
    except Exception as exc:
        raise RuntimeError(f"Failed to generate embeddings: {exc}") from exc
