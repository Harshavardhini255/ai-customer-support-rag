import os
import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_TIMEOUT_SECONDS = 60

SYSTEM_PROMPT = (
    "You are a professional, polite, and concise customer support assistant. "
    "Answer the customer's question using ONLY the provided context. "
    "Carefully compare all numbers, dates, timeframes, and conditions in the context "
    "against the customer's question (for example, 'within 7 days' means any duration "
    "up to and including 7 days, such as 5 days, IS eligible, while more than 7 days is not). "
    "Never contradict the source document or invert its conditions. "
    "Never invent additional policy conditions, timeframes, or facts. "
    "If the answer is not available in the provided context, clearly state that "
    "the information is not available in the current support documentation."
)


def generate_answer(
    question: str,
    context: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Generate a grounded answer using Groq or Ollama."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(context, str) or not context.strip():
        raise ValueError("context must be a non-empty string.")

    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context:\n{context.strip()}\n\n"
                f"Customer Question:\n{question.strip()}"
            ),
        },
    ]

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not configured.")

        url = "https://api.groq.com/openai/v1/chat/completions"
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0,
        }

    elif provider == "ollama":
        base_url = os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        ).rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        url = f"{base_url}/api/chat"
        headers = {}

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0},
        }

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {provider}. Use 'ollama' or 'groq'."
        )

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()

    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            f"Could not connect to {provider} API at {url}."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise TimeoutError(
            f"{provider} request timed out after {timeout} seconds."
        ) from exc

    except requests.exceptions.HTTPError as exc:
        raise RuntimeError(
            f"{provider} returned an HTTP error: {exc}"
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"{provider} request failed: {exc}"
        ) from exc

    answer = ""

    if isinstance(data, dict):
        if provider == "groq":
            choices = data.get("choices", [])
            if choices and isinstance(choices[0], dict):
                message = choices[0].get("message", {})
                if isinstance(message, dict):
                    answer = str(message.get("content", "")).strip()
        else:
            message = data.get("message")
            if isinstance(message, dict):
                answer = str(message.get("content", "")).strip()

            if not answer and "response" in data:
                answer = str(data.get("response", "")).strip()

    if not answer:
        raise ValueError(f"{provider} returned an empty response.")

    return answer
