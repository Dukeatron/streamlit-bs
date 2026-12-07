"""Step 4 - The three prompt versions (Section 2A) and the call to Gemini."""
import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from . import config
from .chunking import Chunk

load_dotenv(config.ROOT / ".env")

PROMPT_V1 = "Answer the guest's question about the hotel."

PROMPT_V2 = "Answer using only the context below."

PROMPT_V3 = f"""You are the concierge assistant for Hotel Aurelia Grand.
- Use ONLY the retrieved context.
- Cite [file, section] after each fact.
- If the answer is not in the context, reply exactly:
  "{config.DECLINE_MESSAGE}"
- Be brief and polite."""


class LLMError(Exception):
    """Generation failed. `str(error)` is safe to show to staff."""


def api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def with_context(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"{c.citation}\n{c.text}" for c in chunks)
    return f"Context:\n{context}\n\nGuest's question: {question}"


def generate(system_prompt: str, message: str) -> tuple[str, str]:
    """Return (answer, the model version that Google says produced it)."""
    if not api_key():
        raise LLMError("GEMINI_API_KEY is not set. On Streamlit Cloud add it under Settings > Secrets; on a laptop add it to .env.")
    try:
        client = genai.Client(api_key=api_key(), http_options=types.HttpOptions(
            timeout=12_000, retry_options=types.HttpRetryOptions(attempts=2, http_status_codes=[500, 502, 503, 504])))
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=message,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
        text = (response.text or "").strip()
    except errors.APIError as e:
        if e.code == 429:
            raise LLMError("Gemini's free-tier limit was reached. Try again later.") from e
        raise LLMError(f"Gemini returned error {e.code}: {e.message}") from e
    except Exception as e:      # timeouts and connection failures
        raise LLMError(f"Could not reach Gemini ({type(e).__name__}).") from e
    if not text:
        raise LLMError("Gemini returned an empty answer.")
    return text, response.model_version or config.GEMINI_MODEL
