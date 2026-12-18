"""Thin wrapper over the Gemini API (google-genai SDK) for generation + embeddings."""
from functools import lru_cache

from google import genai
from google.genai import types

from . import config


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
    return genai.Client(api_key=config.GEMINI_API_KEY)


def generate(prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
    resp = _client().models.generate_content(
        model=config.LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system, temperature=temperature),
    )
    return (resp.text or "").strip()


def embed(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """task: RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions."""
    out = []
    for i in range(0, len(texts), 64):  # batch to stay under request limits
        resp = _client().models.embed_content(
            model=config.EMBED_MODEL,
            contents=texts[i:i + 64],
            config=types.EmbedContentConfig(task_type=task,
                                            output_dimensionality=config.EMBED_DIM),
        )
        out.extend(e.values for e in resp.embeddings)
    return out
