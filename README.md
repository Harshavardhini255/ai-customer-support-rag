# AI Customer Support Agent (with RAG)

A beginner-friendly, step-by-step project to build an AI-powered Customer Support Agent using **Retrieval-Augmented Generation (RAG)** and a 100% local LLM.

## Tech Stack

- **Python 3.11** — core programming language
- **Ollama + `llama3.2:3b`** — runs the language model locally on your machine (free, private, no paid API keys)
- **pypdf** — extracts text from PDF support documents
- **sentence-transformers (`all-MiniLM-L6-v2`)** — converts text into numerical embeddings locally
- **ChromaDB** — local vector database for storing and searching document chunks
- **FastAPI + Uvicorn** — backend REST API server
- **React** *(future phase)* — frontend chat interface

---

## Project Structure

```text
AI-Customer-Support-RAG/
├── app/
│   ├── main.py                # Phase 1 & 6: Health check + FastAPI backend
│   ├── document_processor.py  # Phase 2: PDF text extraction and chunking
│   ├── embedding_service.py   # Phase 3: Local sentence-transformers embeddings
│   ├── vector_store.py        # Phase 3: Persistent ChromaDB vector store
│   ├── ingestion.py           # Phase 4: PDF -> chunks -> embeddings -> ChromaDB
│   ├── retrieval.py           # Phase 4: Question -> embedding -> semantic search
│   ├── llm_service.py         # Phase 5: Local Ollama chat answer generation
│   └── rag_service.py         # Phase 5: Complete RAG question-answering pipeline
├── sample_docs/
│   └── return_policy.pdf      # Phase 2: Sample customer support policy PDF
├── tests/
│   ├── test_main.py               # Phase 1: Unit test for health check
│   ├── test_document_processor.py # Phase 2: Unit tests for PDF & chunking
│   ├── test_embedding_service.py  # Phase 3: Unit tests for embeddings (mocked)
│   ├── test_vector_store.py       # Phase 3: Unit tests for ChromaDB store
│   ├── test_ingestion.py          # Phase 4: Unit tests for ingestion pipeline
│   ├── test_retrieval.py          # Phase 4: Unit tests for retrieval pipeline
│   ├── test_llm_service.py        # Phase 5: Unit tests for Ollama LLM service
│   ├── test_rag_service.py        # Phase 5: Unit tests for complete RAG pipeline
│   └── test_api.py                # Phase 6: Unit tests for FastAPI endpoints
├── test_ollama.py             # Phase 1: Standalone script to test Ollama + llama3.2:3b
├── requirements.txt           # Python dependencies
├── .env.example               # Template for environment variables
├── .gitignore                 # Files Git should ignore (venvs, cache, .env)
└── README.md                  # Project documentation
```

---

## Phase 1: Project Initialization

```powershell
python app/main.py
python -m unittest tests/test_main.py -v
python test_ollama.py
```

---

## Phase 2: PDF Document Extraction & Text Chunking

- **PDF extraction** reads text from every page of a PDF so Python can process it.
- **Text chunking** splits long documents into smaller pieces (~500 characters) for accurate retrieval.
- **Chunk overlap** repeats a small window of text between consecutive chunks so context is not lost at boundaries.

```powershell
python -m unittest tests/test_document_processor.py -v
```

---

## Phase 3: Text Embeddings & Vector Database (ChromaDB)

### What are Embeddings?
An **embedding** is a list of numbers (for example, 384 numbers for `all-MiniLM-L6-v2`) that represents the *meaning* of a sentence. Sentences with similar meanings produce vectors that are close together in mathematical space.

### What is a Vector Database?
A **vector database** stores text chunks alongside their embedding vectors and metadata, and is optimized to quickly find the closest vectors to a search query.

### How Semantic Search Works
Unlike keyword search (which only matches exact words), **semantic search** converts the user's question into an embedding vector and finds chunks with similar *meaning*—for example, matching *"How long do I have to send an item back?"* to *"Customers can return eligible products within 7 days."*

### Why ChromaDB is Useful in RAG
ChromaDB runs locally with persistent disk storage (`data/chroma_db`), needs no external server or paid API, and lets our future RAG pipeline store support documents once and retrieve the most relevant chunks in milliseconds.

### Run Phase 3 Tests

Run all unit tests (Phase 1 + Phase 2 + Phase 3):

```powershell
python -m unittest discover -s tests -v
```

Run only Phase 3 tests:

```powershell
python -m unittest tests/test_embedding_service.py tests/test_vector_store.py -v
```

---

## Phase 4: Document Ingestion & Retrieval Pipeline

### What is Document Ingestion?
**Document ingestion** is the end-to-end process of taking a raw file (like `return_policy.pdf`), extracting its text, splitting it into chunks, generating an embedding vector for each chunk, and saving them into ChromaDB with metadata. Once ingested, the PDF is searchable by meaning.

### How PDF Text Becomes Searchable
1. `extract_text_from_pdf` reads the raw text from the PDF.
2. `chunk_text` splits it into smaller, overlapping pieces.
3. `generate_embeddings` turns each chunk into a 384-number vector.
4. `add_documents` stores the text, vector, and metadata (`source`, `doc_id`, `chunk_index`) in ChromaDB.

### What is Retrieval?
**Retrieval** takes a customer's question, converts it into an embedding vector using the same embedding model, and asks ChromaDB for the `top_k` stored chunks whose vectors are closest in meaning.

### Run Phase 4 Tests

```powershell
python -m unittest tests/test_ingestion.py tests/test_retrieval.py -v
```

Or run the entire test suite (Phases 1–4):

```powershell
python -m unittest discover -s tests -v
```

### Example Ingestion & Retrieval

```powershell
python -c "from app.ingestion import ingest_pdf; from app.retrieval import retrieve_relevant_chunks; print(ingest_pdf('sample_docs/return_policy.pdf')); print(retrieve_relevant_chunks('Can I return a product after 5 days?', top_k=2))"
```

---

## Phase 5: LLM Answer Generation & Complete RAG Pipeline

### What is LLM Answer Generation?
**LLM answer generation** uses a language model (`llama3.2:3b` running locally in Ollama) to read the retrieved document chunks and write a polite, clear, natural-language answer to the customer's question.

### How Retrieval and Generation Work Together
1. **Retrieve:** `retrieve_relevant_chunks()` searches ChromaDB for the most relevant policy chunks.
2. **Augment:** `answer_customer_question()` formats those chunks into a clean context block.
3. **Generate:** `generate_answer()` sends the context + question + strict system prompt to Ollama and returns the final answer.

### What is Grounding & Why Hallucination Prevention Matters
**Grounding** means forcing the LLM to base its answer strictly on the retrieved documents rather than its general training memory. In customer support, **hallucination prevention** is critical so the AI never invents fake refund windows, prices, or policies—and instead honestly says when information is unavailable.

### Run the Complete Pipeline & All Unit Tests

Run all unit tests (Phases 1–5):

```powershell
python -m unittest discover -s tests -v
```

Run an end-to-end customer question (requires `sample_docs/return_policy.pdf` ingested and Ollama running):

```powershell
python -c "from app.rag_service import answer_customer_question; print(answer_customer_question('Can I return my product after 5 days?'))"
```

---

## Phase 6: FastAPI Backend Development

### What is FastAPI & What are REST APIs?
A **REST API** lets a frontend app (like React) talk to your Python backend over HTTP using JSON and file uploads. **FastAPI** is a modern Python web framework that automatically validates requests with Pydantic and generates interactive API docs at `/docs` (Swagger UI).

### Endpoints
- **`GET /health`** — Returns backend status and Ollama configuration.
- **`POST /chat`** — Accepts JSON (`{"question": "...", "top_k": 3}`), runs `answer_customer_question()`, and returns the grounded answer and source metadata.
- **`POST /ingest`** — Accepts a `.pdf` file upload, saves it temporarily, runs `ingest_pdf()`, cleans up the temporary file, and returns the ingestion summary.

### How React Will Communicate with the Backend
CORS is configured to allow requests from `http://localhost:5173` (the local Vite/React dev server), so React can call `POST /chat` and `POST /ingest` directly using `fetch` or `axios`.

### Start the Backend Server

```powershell
python -m uvicorn app.main:app --reload
```

Then open:
- Health Check: http://127.0.0.1:8000/health
- Interactive Swagger UI: http://127.0.0.1:8000/docs

### Run Phase 6 API Tests

```powershell
python -m unittest tests/test_api.py -v
```

Or run all tests (Phases 1–6):

```powershell
python -m unittest discover -s tests -v
```
