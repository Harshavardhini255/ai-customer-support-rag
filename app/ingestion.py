"""Document ingestion pipeline: PDF -> chunks -> embeddings -> ChromaDB (Phase 4)."""

from pathlib import Path
from typing import Any

from app.document_processor import chunk_text, extract_text_from_pdf
from app.embedding_service import generate_embeddings
from app.vector_store import DEFAULT_PERSIST_DIR, add_documents, create_collection


def ingest_pdf(
    file_path: str | Path,
    chunk_size: int = 500,
    overlap: int = 50,
    collection: Any = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
) -> dict[str, Any]:
    """Extract, chunk, embed, and store a PDF document in ChromaDB.

    If the same filename is ingested again, its previous chunks are replaced
    so duplicate entries are not accumulated.
    """
    path = Path(file_path)
    filename = path.name
    doc_id = filename

    extracted_text = extract_text_from_pdf(path)
    if not extracted_text or not extracted_text.strip():
        raise ValueError(f"PDF contains no extractable text: {filename}")

    chunks = chunk_text(extracted_text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError(f"No non-empty chunks could be created from: {filename}")

    embeddings = generate_embeddings(chunks)
    metadatas = [
        {
            "source": filename,
            "doc_id": doc_id,
            "chunk_index": idx,
        }
        for idx in range(len(chunks))
    ]

    target_collection = (
        collection
        if collection is not None
        else create_collection(persist_directory=persist_directory)
    )

    # Remove any previous chunks for this document before inserting updated ones.
    target_collection.delete(where={"doc_id": doc_id})

    stored_ids = add_documents(
        chunks=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        collection=target_collection,
    )

    return {
        "filename": filename,
        "doc_id": doc_id,
        "total_chunks": len(chunks),
        "status": "success",
        "document_ids": stored_ids,
    }
