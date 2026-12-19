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


def agent_step(contents: list, system: str, tools: list[dict], allow_tools: bool = True):
    """One turn of Gemini function calling.

    contents : conversation so far (google-genai Content objects)
    tools    : JSON-schema function declarations ({name, description, parameters})
    Returns (model_content, calls, text) where calls = [(name, args), ...]. The model turn is
    returned as-is so it can be appended to `contents` (it carries Gemini's thought signatures).
    """
    decls = [types.FunctionDeclaration(**t) for t in tools]
    mode = "AUTO" if allow_tools else "NONE"
    resp = _client().models.generate_content(
        model=config.LLM_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system, temperature=0.2,
            tools=[types.Tool(function_declarations=decls)],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode)),
        ),
    )
    content = resp.candidates[0].content if resp.candidates else types.Content(role="model", parts=[])
    calls = [(fc.name, dict(fc.args or {})) for fc in (resp.function_calls or [])]
    text = "" if calls else (resp.text or "").strip()
    return content, calls, text


def user_turn(text: str):
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def tool_results_turn(results: list[tuple[str, dict]]):
    return types.Content(role="user", parts=[types.Part.from_function_response(name=n, response=r)
                                             for n, r in results])
