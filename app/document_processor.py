"""PDF text extraction and character-based text chunking utilities (Phase 2)."""

from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_text_from_pdf(file_path: str | Path) -> str:
    """Extract and combine text from all pages of a PDF file.

    Raises:
        FileNotFoundError: If the file does not exist or is not a file.
        ValueError: If the file is not a valid or readable PDF.
    """
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        reader = PdfReader(str(path))
        pages_text: list[str] = []

        for page in reader.pages:
            page_text = page.extract_text() or ""
            cleaned = page_text.strip()
            if cleaned:
                pages_text.append(cleaned)

        return "\n\n".join(pages_text)
    except PdfReadError as exc:
        raise ValueError(f"Invalid or corrupted PDF file: {path}") from exc
    except Exception as exc:
        raise ValueError(f"Could not read PDF file '{path}': {exc}") from exc


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """Split text into overlapping character-based chunks, preserving word boundaries.

    Args:
        text: The input text to split.
        chunk_size: Maximum target number of characters per chunk (must be > 0).
        overlap: Number of overlapping characters between consecutive chunks
            (must be >= 0 and < chunk_size).

    Returns:
        A list of non-empty text chunks.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    if not text or not text.strip():
        return []

    cleaned_text = text.strip()
    total_length = len(cleaned_text)
    chunks: list[str] = []
    start = 0

    while start < total_length:
        end = min(start + chunk_size, total_length)

        # Avoid cutting a word in half when there is a whitespace boundary inside the window.
        if end < total_length:
            last_space = cleaned_text.rfind(" ", start, end)
            last_newline = cleaned_text.rfind("\n", start, end)
            boundary = max(last_space, last_newline)
            if boundary > start:
                end = boundary

        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= total_length:
            break

        # Move back by `overlap` characters, while ensuring forward progress.
        next_start = max(end - overlap, start + 1)

        # Snap forward to the next word boundary if `next_start` landed mid-word.
        if next_start > 0 and not cleaned_text[next_start - 1].isspace():
            next_space = cleaned_text.find(" ", next_start, end)
            next_newline = cleaned_text.find("\n", next_start, end)
            candidates = [pos for pos in (next_space, next_newline) if pos != -1]
            if candidates:
                next_start = min(candidates) + 1

        while next_start < total_length and cleaned_text[next_start].isspace():
            next_start += 1

        start = next_start

    return chunks
