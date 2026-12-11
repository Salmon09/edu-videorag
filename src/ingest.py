"""Video/URL -> audio -> Whisper transcript (timestamped) -> chunks -> embeddings -> Pinecone.

CLI:  python -m src.ingest <youtube-url-or-local-file> [--video-id my_lecture]
"""
import argparse
import hashlib
import json
from pathlib import Path

from . import config, llm, store
from .chunking import Segment, chunk_segments


def _video_id_for(source: str) -> str:
    return "v" + hashlib.md5(source.encode()).hexdigest()[:10]


def fetch_audio(source: str, video_id: str) -> Path:
    """Local file -> returned as-is. URL -> best audio downloaded with yt-dlp."""
    p = Path(source)
    if p.exists():
        return p
    import yt_dlp
    opts = {"format": "bestaudio/best", "quiet": True,
            "outtmpl": str(config.AUDIO_DIR / f"{video_id}.%(ext)s")}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=True)
        return Path(ydl.prepare_filename(info))


def transcribe(audio: Path) -> list[Segment]:
    from faster_whisper import WhisperModel
    model = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE,
                         compute_type="int8" if config.WHISPER_DEVICE == "cpu" else "float16")
    segments, _ = model.transcribe(str(audio), vad_filter=True)
    return [Segment(s.start, s.end, s.text) for s in segments]


def transcript_path(video_id: str) -> Path:
    return config.TRANSCRIPT_DIR / f"{video_id}.json"


def ingest(source: str, video_id: str | None = None, progress=print) -> dict:
    video_id = video_id or _video_id_for(source)
    tpath = transcript_path(video_id)

    if tpath.exists():  # transcription is the slow step: cache it
        progress("Using cached transcript")
        data = json.loads(tpath.read_text())
        segments = [Segment(**s) for s in data["segments"]]
    else:
        progress("Fetching audio…")
        audio = fetch_audio(source, video_id)
        progress(f"Transcribing with Whisper ({config.WHISPER_MODEL})…")
        segments = transcribe(audio)
        tpath.write_text(json.dumps({
            "video_id": video_id, "source": source,
            "segments": [s.__dict__ for s in segments]}, indent=1))

    chunks = chunk_segments(segments, video_id, config.CHUNK_SEC, config.OVERLAP_SEC)
    progress(f"Embedding {len(chunks)} chunks…")
    vectors = llm.embed([c.text for c in chunks], task="RETRIEVAL_DOCUMENT")
    store.upsert_chunks(chunks, vectors)
    progress("Done")
    return {"video_id": video_id, "source": source,
            "segments": len(segments), "chunks": len(chunks)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--video-id")
    args = ap.parse_args()
    print(json.dumps(ingest(args.source, args.video_id), indent=2))
