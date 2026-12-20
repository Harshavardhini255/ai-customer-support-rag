"""Verify local Ollama connectivity using the llama3.2:3b model."""

import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = f"{os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}/api/generate"
MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
REQUEST_TIMEOUT_SECONDS = 60


def ask_ollama(prompt: str) -> str:
    """Send a prompt to the local Ollama /api/generate endpoint and return the response text."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("response", "").strip()


def main() -> int:
    question = (
        "In 2-3 simple sentences, what is RAG (Retrieval-Augmented Generation) "
        "and why is it useful for a customer support AI agent?"
    )

    print(f"Connecting to: {OLLAMA_URL}")
    print(f"Model: {MODEL_NAME}")
    print(f"Question: {question}\n")

    try:
        answer = ask_ollama(question)
        print("Ollama Response:")
        print(answer)
        return 0
    except requests.exceptions.ConnectionError:
        print(
            "Error: Could not connect to Ollama at "
            f"{OLLAMA_URL}. Make sure Ollama is running (e.g., `ollama serve`)."
        )
        return 1
    except requests.exceptions.Timeout:
        print(
            f"Error: Request to Ollama timed out after {REQUEST_TIMEOUT_SECONDS} seconds. "
            "The model may still be loading into memory; try running the script again."
        )
        return 1
    except requests.exceptions.HTTPError as exc:
        print(f"Error: Ollama returned an HTTP error: {exc}")
        return 1
    except requests.exceptions.RequestException as exc:
        print(f"Error: Unexpected request failure: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
