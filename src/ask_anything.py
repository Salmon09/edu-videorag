"""Ask anything: a short answer from lecture videos on YouTube, or from the web if none fits.

1. Search YouTube for lectures, read their captions, answer ONLY from those excerpts,
   linking each fact to the moment in the video that says it.
2. If no lecture covers the question (or YouTube is unreachable), answer with Google Search
   grounding and link the web pages used.
"""
from __future__ import annotations

import re
import time
from typing import Callable

from . import config, llm, store
from .chunking import chunk_segments, fmt_ts
from .web_search import Video, fetch_many, search_videos

NOT_FOUND = "I couldn't find a reliable source that explains this."

SYSTEM_VIDEO = f"""You answer doubts from engineering students and junior developers.
Answer in 2 to 4 short sentences, using ONLY the lecture excerpts provided.
- After each fact, cite its excerpt tag, e.g. [S2]. Use only tags given.
- Plain language; define any jargon.
- If the excerpts do not answer the question, reply exactly: "{NOT_FOUND}\""""

SYSTEM_WEB = """You answer doubts from engineering students and junior developers.
Search the web, then answer in 2 to 4 short sentences, in plain language.
Use only what reliable sources say; if they do not answer it, say you could not find it."""


def _web_id(video_id: str) -> str:
    return f"yt_{video_id}"


def ensure_indexed(video: Video, segments) -> int:
    """Embed a video's captions once; later questions reuse the vectors in Pinecone."""
    vid = _web_id(video.video_id)
    if store.has_vector(f"{vid}-0000", store.WEB_NAMESPACE):
        return 0
    chunks = chunk_segments(segments, vid, config.WEB_CHUNK_SEC, 5.0)
    if not chunks:
        return 0
    vectors = llm.embed([c.text for c in chunks], task="RETRIEVAL_DOCUMENT")
    store.upsert_chunks(chunks, vectors, namespace=store.WEB_NAMESPACE,
                        extra={"yt_id": video.video_id, "title": video.title[:200],
                               "channel": video.channel[:100]})
    return len(chunks)


def cited_tags(answer: str) -> list[int]:
    """[S1], [S2, S3] -> [1, 2, 3] in order of first use."""
    out = []
    for group in re.findall(r"\[(S\d+(?:\s*,\s*S\d+)*)\]", answer):
        for n in re.findall(r"S(\d+)", group):
            if int(n) not in out:
                out.append(int(n))
    return out


def _video_source(hit: dict) -> dict:
    start = int(hit["start"])
    return {"title": f"{hit['title']} ({hit['channel']}, {fmt_ts(start)})",
            "url": f"https://www.youtube.com/watch?v={hit['yt_id']}&t={start}s"}


def _link_citations(answer: str, hits: list[dict]) -> tuple[str, list[dict]]:
    """Replace [S2] tags with numbered links [1](url); drop tags the model invented."""
    order = [n for n in cited_tags(answer) if 1 <= n <= len(hits)]
    sources = [_video_source(hits[n - 1]) for n in order]
    number = {n: i for i, n in enumerate(order, 1)}

    def repl(m):
        refs = [int(n) for n in re.findall(r"S(\d+)", m.group(1)) if int(n) in number]
        return " ".join(f"[[{number[n]}]]({sources[number[n] - 1]['url']})" for n in refs)
    return re.sub(r"\s*\[(S\d+(?:\s*,\s*S\d+)*)\]", lambda m: (" " + repl(m)) if repl(m) else "",
                  answer).strip(), sources


def _short(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e).splitlines()[0][:140]}" if str(e) else type(e).__name__


def _from_videos(question: str, progress, why: list[str]) -> tuple[str, list[dict]] | None:
    """Answer from YouTube lectures, or None if they don't cover it / YouTube is unreachable."""
    try:
        progress("Searching lecture videos…")
        candidates = search_videos(question)
    except Exception as e:  # noqa: BLE001  network, quota, YouTube blocking cloud hosts
        why.append(f"videos: search failed ({_short(e)})")
        return None
    found = fetch_many(candidates, config.WEB_VIDEOS)
    if not found:
        why.append(f"videos: none of {len(candidates)} videos had readable captions")
        return None
    for video, segs in found:
        ensure_indexed(video, segs)
    qvec = llm.embed([question], task="RETRIEVAL_QUERY")[0]
    hits = store.query_videos(qvec, [_web_id(v.video_id) for v, _ in found], config.WEB_TOP_K)
    best = max((h["score"] for h in hits), default=0.0)
    if best < config.MIN_SCORE:
        why.append(f"videos: weak match ({best:.2f})")
        return None
    context = "\n\n".join(f"[S{i}] {h['title']} ({fmt_ts(h['start'])})\n{h['text']}"
                          for i, h in enumerate(hits, 1))
    progress("Writing the answer…")
    answer = llm.generate(f"Lecture excerpts:\n\n{context}\n\nQuestion: {question}", system=SYSTEM_VIDEO)
    if NOT_FOUND in answer:
        why.append("videos: lectures did not cover it")
        return None
    text, sources = _link_citations(answer, hits)
    if not sources:
        why.append("videos: answer had no valid citations")
    return (text, sources) if sources else None


def ask_web(question: str, progress: Callable[[str], None] = lambda *_: None) -> dict:
    t0 = time.perf_counter()
    why: list[str] = []
    via, answered = "videos", _from_videos(question, progress, why)
    if answered is None:
        via = "web"
        progress("Searching the web…")
        try:
            text, sources = llm.generate_web(question, system=SYSTEM_WEB)
            if not text or not sources:
                why.append("web: no sources returned")
        except Exception as e:  # noqa: BLE001
            text, sources = "", []
            why.append(f"web: {_short(e)}")
        answered = (text, sources) if text and sources else (NOT_FOUND, [])
    answer, sources = answered
    return {"question": question, "answer": answer, "sources": sources,
            "via": via if sources else "none", "refused": not sources, "why": why,
            "latency_s": round(time.perf_counter() - t0, 2)}
