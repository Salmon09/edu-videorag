"""Turn timestamped Whisper segments into overlapping time-window chunks."""
from dataclasses import dataclass, asdict


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Chunk:
    chunk_id: str
    video_id: str
    start: float
    end: float
    text: str

    def to_dict(self):
        return asdict(self)


def fmt_ts(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def chunk_segments(segments: list[Segment], video_id: str,
                   chunk_sec: float = 60.0, overlap_sec: float = 10.0) -> list[Chunk]:
    """Greedy windowing: add segments until the window reaches chunk_sec, then
    start the next window from the segments that fall in the last overlap_sec."""
    if not segments:
        return []
    chunks, window, i = [], [], 0
    while i < len(segments):
        window.append(segments[i])
        span = window[-1].end - window[0].start
        last = i == len(segments) - 1
        if span >= chunk_sec or last:
            text = " ".join(s.text.strip() for s in window).strip()
            chunks.append(Chunk(
                chunk_id=f"{video_id}-{len(chunks):04d}",
                video_id=video_id,
                start=window[0].start,
                end=window[-1].end,
                text=text,
            ))
            if last:
                break
            cutoff = window[-1].end - overlap_sec
            carry = [s for s in window if s.start >= cutoff]
            # never carry the whole window (would loop forever)
            window = carry if len(carry) < len(window) else []
        i += 1
    return chunks
