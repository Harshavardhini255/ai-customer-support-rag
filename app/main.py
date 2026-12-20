"""FastAPI backend and health-check module for the AI Customer Support Agent (Phase 6)."""

import os
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.ingestion import ingest_pdf
from app.rag_service import answer_customer_question
from app.vector_store import create_collection

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"


def health_check() -> dict[str, str]:
    """Return basic application status and configured Ollama settings."""
    return {
        "status": "ok",
        "service": "ai-customer-support-rag",
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
    }


class ChatRequest(BaseModel):
    """Request body for the POST /chat endpoint."""

    question: str = Field(..., min_length=1, description="Customer support question")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question cannot be empty or whitespace only.")
        return cleaned


class ChatResponse(BaseModel):
    """Response body for the POST /chat endpoint."""

    question: str
    answer: str
    retrieved_sources: list[dict[str, Any]]
    number_of_chunks_used: int


class IngestionResponse(BaseModel):
    """Response body for the POST /ingest endpoint."""

    filename: str
    total_chunks: int
    status: str



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the sample knowledge base when the vector store is empty."""
    collection = create_collection()
    sample_pdf = PROJECT_ROOT / "sample_docs" / "return_policy.pdf"

    if collection.count() == 0 and sample_pdf.exists():
        print("Empty knowledge base. Loading sample return policy PDF...")
        result = ingest_pdf(sample_pdf, collection=collection)
        print(f"Sample PDF loaded: {result['total_chunks']} chunks.")
    elif collection.count() > 0:
        print("Existing knowledge base found. Skipping sample ingestion.")
    else:
        print("WARNING: Sample PDF not found.")

    yield


app = FastAPI(lifespan=lifespan,
    title="AI Customer Support Agent (RAG)",
    description=(
        "Local Retrieval-Augmented Generation API powered by FastAPI, "
        "ChromaDB, sentence-transformers, and Ollama."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", *[origin.strip().rstrip("/") for origin in os.getenv("FRONTEND_URLS", "").split(",") if origin.strip()]],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
def get_health() -> dict[str, str]:
    """Check whether the FastAPI backend is running."""
    return health_check()


@app.post("/chat", response_model=ChatResponse, tags=["RAG"])
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a customer support question using retrieved knowledge base context."""
    try:
        result = answer_customer_question(
            question=request.question,
            top_k=request.top_k,
        )
        return ChatResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {exc}",
        ) from exc


@app.post("/ingest", response_model=IngestionResponse, tags=["Documents"])
async def ingest_document(file: UploadFile = File(...)) -> IngestionResponse:
    """Upload a PDF document and ingest its chunks into ChromaDB."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename.",
        )

    safe_filename = Path(file.filename).name
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are supported.",
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = UPLOADS_DIR / safe_filename

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF file is empty.",
            )

        temp_path.write_bytes(contents)
        summary = ingest_pdf(temp_path)
        return IngestionResponse(
            filename=summary["filename"],
            total_chunks=summary["total_chunks"],
            status=summary["status"],
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest PDF: {exc}",
        ) from exc
    finally:
        await file.close()
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    result = health_check()
    print("Health Check Result:")
    for key, value in result.items():
        print(f"  {key}: {value}")

