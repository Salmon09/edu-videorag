"""Grounded Q&A over one lecture: retrieve -> answer only from context -> cite [mm:ss]."""
import re
import time

from . import config, llm, store
from .chunking import fmt_ts

NOT_COVERED = "This doesn't seem to be covered in the lecture."

SYSTEM = f"""You are a teaching assistant answering a student's doubt about a recorded lecture.
Rules:
- Use ONLY the lecture excerpts provided. Do not use outside knowledge.
- After every claim, cite the excerpt timestamp in square brackets exactly as given, e.g. [12:30].
- If the excerpts do not contain the answer, reply exactly: "{NOT_COVERED}"
- Be concise and clear; explain simply, like a good tutor."""


def retrieve(question: str, video_id: str, top_k: int | None = None) -> list[dict]:
    qvec = llm.embed([question], task="RETRIEVAL_QUERY")[0]
    hits = store.query(qvec, video_id, top_k or config.TOP_K)
    return sorted(hits, key=lambda h: h["start"])  # chronological reads better


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{fmt_ts(h['start'])}] (until {fmt_ts(h['end'])})\n{h['text']}"
                       for h in hits)


def cited_seconds(answer: str) -> list[int]:
    """Parse [mm:ss] / [h:mm:ss] citations (also grouped like [03:47, 08:31]) into seconds."""
    out = []
    for group in re.findall(r"\[([0-9:,\s]+)\]", answer):
        for ts in re.findall(r"\d+(?::\d{2}){1,2}", group):
            parts = [int(p) for p in ts.split(":")]
            while len(parts) < 3:
                parts.insert(0, 0)
            h, m, s = parts
            out.append(h * 3600 + m * 60 + s)
    return sorted(set(out))


def ask(question: str, video_id: str) -> dict:
    t0 = time.perf_counter()
    hits = retrieve(question, video_id)
    best = max((h["score"] for h in hits), default=0.0)

    if best < config.MIN_SCORE:  # retrieval too weak -> refuse instead of guessing
        answer, refused = NOT_COVERED, True
    else:
        prompt = f"Lecture excerpts:\n\n{build_context(hits)}\n\nStudent question: {question}"
        answer = llm.generate(prompt, system=SYSTEM)
        refused = NOT_COVERED in answer

    return {
        "question": question,
        "answer": answer,
        "refused": refused,
        "citations": cited_seconds(answer),
        "sources": hits,
        "best_score": best,
        "latency_s": round(time.perf_counter() - t0, 2),
    }
