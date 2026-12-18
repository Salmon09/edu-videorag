"""Answer SPPU syllabus doubts from the curated lecture library (no live YouTube calls).

question (+ subject) -> library search -> weak match? "outside the syllabus"
                                       -> Gemini: 2-4 sentences ONLY from the excerpts, each fact
                                          linked to the second in the lecture where it is said
"""
from __future__ import annotations

import re
import time

from . import config, llm, store
from .chunking import fmt_ts

NOT_COVERED = "This doesn't seem to be covered in the lectures for this syllabus."

SYSTEM = f"""You answer SPPU engineering students' doubts like a good teacher.
Answer in 2 to 4 short sentences, using ONLY the lecture excerpts provided.
- After each fact, cite its excerpt tag, e.g. [S2]. Use only tags given.
- Use the correct technical terms students write in exams; keep it plain and clear.
- If the excerpts do not answer the question, reply exactly: "{NOT_COVERED}\""""


def cited_tags(answer: str) -> list[int]:
    """[S1], [S2, S3] -> [1, 2, 3] in order of first use."""
    out = []
    for group in re.findall(r"\[(S\d+(?:\s*,\s*S\d+)*)\]", answer):
        for n in re.findall(r"S(\d+)", group):
            if int(n) not in out:
                out.append(int(n))
    return out


def source_of(hit: dict) -> dict:
    start, end = int(hit["start"]), int(hit["end"]) + 1
    return {"title": f"{hit['title']} ({hit['channel']}, {fmt_ts(start)})",
            "url": f"https://www.youtube.com/watch?v={hit['yt_id']}&t={start}s",
            "yt_id": hit["yt_id"], "start": start, "end": end}


def embed_url(yt_id: str, start: int, end: int) -> str:
    """YouTube player that starts at `start` and stops at `end` (seconds)."""
    return f"https://www.youtube.com/embed/{yt_id}?start={int(start)}&end={int(end)}&rel=0"


def link_citations(answer: str, hits: list[dict]) -> tuple[str, list[dict], list[int]]:
    """[S2] -> numbered link [[1]](url) to that moment; tags the model invented are dropped."""
    order = [n for n in cited_tags(answer) if 1 <= n <= len(hits)]
    sources = [source_of(hits[n - 1]) for n in order]
    number = {n: i for i, n in enumerate(order, 1)}

    def repl(m):
        refs = [int(n) for n in re.findall(r"S(\d+)", m.group(1)) if int(n) in number]
        links = " ".join(f"[[{number[n]}]]({sources[number[n] - 1]['url']})" for n in refs)
        return f" {links}" if links else ""
    text = re.sub(r"\s*\[(S\d+(?:\s*,\s*S\d+)*)\]", repl, answer).strip()
    return text, sources, order


def answer(question: str, subject_code: str | None = None) -> dict:
    t0 = time.perf_counter()
    qvec = llm.embed([question], task="RETRIEVAL_QUERY")[0]
    hits = store.query_filtered(qvec, config.TOP_K, store.SYLLABUS_NAMESPACE,
                                {"subject": subject_code} if subject_code else None)
    best = max((h["score"] for h in hits), default=0.0)
    out = {"question": question, "subject": subject_code, "answer": NOT_COVERED, "sources": [],
           "unit": None, "refused": True, "best_score": round(best, 3)}

    if best >= config.MIN_SCORE:
        context = "\n\n".join(
            f"[S{i}] {h['title']} — {h['channel']} ({fmt_ts(h['start'])})\n{h['text']}"
            for i, h in enumerate(hits, 1))
        raw = llm.generate(f"Lecture excerpts:\n\n{context}\n\nStudent question: {question}", system=SYSTEM)
        if NOT_COVERED not in raw:
            text, sources, order = link_citations(raw, hits)
            if sources:
                top = hits[order[0] - 1]
                out.update(answer=text, sources=sources, refused=False,
                           unit={"subject": top.get("subject"), "unit": top.get("unit"),
                                 "unit_title": top.get("unit_title"), "topic": top.get("topic")})
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    return out
