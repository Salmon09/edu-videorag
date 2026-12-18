"""Find lecture videos on YouTube for a question and fetch their timestamped captions.

Search uses the official YouTube Data API when YOUTUBE_API_KEY is set (reliable on cloud
hosts), otherwise yt-dlp's built-in search (no key needed, best on a laptop).
Captions come from youtube-transcript-api: no audio download, no Whisper, ~1 s per video.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from . import config
from .chunking import Segment

log = logging.getLogger(__name__)

YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass
class Video:
    video_id: str
    title: str
    channel: str
    duration: int  # seconds, 0 if unknown

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


def _keep(v: Video) -> bool:
    """Lecture-length videos only: skip shorts and multi-hour streams."""
    return bool(YT_ID.match(v.video_id)) and (
        v.duration == 0 or config.MIN_VIDEO_SEC <= v.duration <= config.MAX_VIDEO_SEC)


def _search_api(query: str, n: int) -> list[Video]:
    import httpx

    base = "https://www.googleapis.com/youtube/v3"
    r = httpx.get(f"{base}/search", timeout=15, params={
        "key": config.YOUTUBE_API_KEY, "q": query, "part": "snippet", "type": "video",
        "maxResults": n * 2, "relevanceLanguage": "en", "videoCaption": "closedCaption",
        "safeSearch": "strict"})
    r.raise_for_status()
    items = r.json().get("items", [])
    ids = [it["id"]["videoId"] for it in items]
    if not ids:
        return []
    d = httpx.get(f"{base}/videos", timeout=15, params={
        "key": config.YOUTUBE_API_KEY, "id": ",".join(ids), "part": "contentDetails"})
    d.raise_for_status()
    durations = {it["id"]: _iso_duration(it["contentDetails"]["duration"]) for it in d.json()["items"]}
    return [Video(it["id"]["videoId"], it["snippet"]["title"], it["snippet"]["channelTitle"],
                  durations.get(it["id"]["videoId"], 0)) for it in items]


def _iso_duration(s: str) -> int:
    m = re.match(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return 0
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


def _search_ytdlp(query: str, n: int) -> list[Video]:
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{n * 2}:{query}", download=False)
    return [Video(e.get("id", ""), e.get("title", ""), e.get("channel") or e.get("uploader") or "",
                  int(e.get("duration") or 0)) for e in (info or {}).get("entries", []) if e]


def search_videos(question: str, n: int | None = None) -> list[Video]:
    n = n or config.WEB_VIDEOS
    query = f"{question} lecture explained"
    found = _search_api(query, n) if config.YOUTUBE_API_KEY else _search_ytdlp(query, n)
    seen, out = set(), []
    for v in found:
        if _keep(v) and v.video_id not in seen:
            seen.add(v.video_id)
            out.append(v)
    return out[: n + 2]  # a couple spare: some will have no captions


def _cache_path(video_id: str):
    return config.TRANSCRIPT_DIR / f"yt_{video_id}.json"


def fetch_captions(video: Video) -> list[Segment] | None:
    """Timestamped caption segments, or None if the video has none / YouTube refuses."""
    path = _cache_path(video.video_id)
    if path.exists():
        return [Segment(**s) for s in json.loads(path.read_text())["segments"]]
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        fetched = YouTubeTranscriptApi().fetch(video.video_id, languages=["en", "en-IN", "en-US", "hi"])
    except Exception as e:  # noqa: BLE001  no captions, disabled, IP blocked, ...
        log.info("No captions for %s: %s", video.video_id, type(e).__name__)
        return None
    segs = [Segment(float(s.start), float(s.start + s.duration), s.text.replace("\n", " "))
            for s in fetched.snippets if s.text.strip() and s.text.strip() != "[Music]"]
    if not segs:
        return None
    path.write_text(json.dumps({"video": asdict(video), "segments": [asdict(s) for s in segs]}))
    return segs


def fetch_many(videos: list[Video], want: int) -> list[tuple[Video, list[Segment]]]:
    """Fetch captions in parallel; keep the first `want` videos (in search order) that have them."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_captions, videos))
    return [(v, s) for v, s in zip(videos, results) if s][:want]
