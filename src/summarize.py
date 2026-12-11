"""Chapter-wise lecture summary (map-reduce) from the cached transcript."""
import json

from . import config, llm
from .chunking import Segment, chunk_segments, fmt_ts
from .ingest import transcript_path

CHAPTER_SEC = 300  # ~5-minute chapters


def summarize(video_id: str) -> dict:
    data = json.loads(transcript_path(video_id).read_text())
    segs = [Segment(**s) for s in data["segments"]]
    chapters = chunk_segments(segs, video_id, CHAPTER_SEC, overlap_sec=0)

    # map: one short summary per chapter
    out = []
    for ch in chapters:
        title_and_points = llm.generate(
            "Summarise this part of a lecture transcript.\n"
            "Line 1: a short chapter title (max 8 words).\n"
            "Then 2-4 bullet points of the key ideas. Use only what is said.\n\n"
            f"Transcript:\n{ch.text}")
        out.append({"start": ch.start, "end": ch.end, "ts": fmt_ts(ch.start),
                    "summary": title_and_points})

    # reduce: overall summary from chapter summaries
    joined = "\n\n".join(f"[{c['ts']}] {c['summary']}" for c in out)
    overview = llm.generate(
        "Write a 5-7 sentence overview of the whole lecture from these chapter notes, "
        "then list 3-5 key takeaways as bullets.\n\n" + joined)
    return {"video_id": video_id, "overview": overview, "chapters": out}


if __name__ == "__main__":
    import sys
    print(json.dumps(summarize(sys.argv[1]), indent=2))
