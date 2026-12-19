"""Find lecture videos on YouTube for a question and fetch their timestamped captions.

Search uses the official YouTube Data API when YOUTUBE_API_KEY is set (reliable on cloud
hosts), otherwise yt-dlp's built-in search (no key needed, best on a laptop).
Captions come from youtube-transcript-api (~1 s per video), then yt-dlp's caption track.
If both are refused and WHISPER_FALLBACK is on (the library builder's --whisper flag), the
lecture audio is downloaded and transcribed locally with Whisper, so YouTube's caption rate
limits no longer stop the build.
"""
from __future__ import annotations

import json
import logging
import re
import time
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


CAPTION_LANGS = ["en", "en-IN", "en-US", "en-GB", "hi"]
last_caption_error: str = ""   # why the most recent fetch failed (shown by the library builder)
last_source: str = ""          # "captions" or "whisper": where the last transcript came from
_captions_blocked_until = 0.0  # after a 429, skip the caption routes for a while
_BLOCK_WORDS = ("429", "too many requests", "ipblocked", "requestblocked", "blocked")


def _clean(segs: list[Segment]) -> list[Segment]:
    return [s for s in segs if s.text.strip() and s.text.strip() not in {"[Music]", "[Applause]"}]


def _captions_transcript_api(video_id: str) -> list[Segment]:
    from youtube_transcript_api import YouTubeTranscriptApi

    fetched = YouTubeTranscriptApi().fetch(video_id, languages=CAPTION_LANGS)
    return [Segment(float(s.start), float(s.start + s.duration), s.text.replace("\n", " "))
            for s in fetched.snippets]


def _parse_json3(data: dict) -> list[Segment]:
    """YouTube's json3 caption format: events with tStartMs, dDurationMs and text segs."""
    out = []
    for ev in data.get("events", []):
        text = "".join(seg.get("utf8", "") for seg in ev.get("segs") or []).replace("\n", " ").strip()
        if text:
            start = ev.get("tStartMs", 0) / 1000
            out.append(Segment(start, start + ev.get("dDurationMs", 0) / 1000, text))
    return out


def _captions_ytdlp(video_id: str) -> list[Segment]:
    """Fallback route: yt-dlp lists the caption tracks, then we download the json3 track."""
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        tracks = {**(info.get("automatic_captions") or {}), **(info.get("subtitles") or {})}
        for lang in CAPTION_LANGS:
            fmt = next((f for f in tracks.get(lang, []) if f.get("ext") == "json3"), None)
            if fmt:
                return _parse_json3(json.loads(ydl.urlopen(fmt["url"]).read().decode("utf-8")))
    raise LookupError("no English or Hindi captions")


_whisper_model = None


def _transcript_whisper(video: Video) -> list[Segment]:
    """Download the lowest-bitrate audio track and transcribe it on this machine."""
    global _whisper_model
    if video.duration and video.duration > config.WHISPER_MAX_SEC:
        raise ValueError(f"too long for Whisper ({video.duration // 60} min)")
    import yt_dlp
    from faster_whisper import WhisperModel

    out = config.AUDIO_DIR / f"yt_{video.video_id}.%(ext)s"
    opts = {"format": "worstaudio[ext=m4a]/worstaudio/bestaudio", "quiet": True,
            "no_warnings": True, "outtmpl": str(out)}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video.url, download=True)
        audio = ydl.prepare_filename(info)
    try:
        if _whisper_model is None:
            _whisper_model = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE,
                                          compute_type="int8" if config.WHISPER_DEVICE == "cpu" else "float16")
        segments, _ = _whisper_model.transcribe(audio, language="en", vad_filter=True,
                                                beam_size=config.WHISPER_BEAM,
                                                condition_on_previous_text=False)
        return [Segment(float(x.start), float(x.end), x.text.strip()) for x in segments]
    finally:
        try:
            import os
            os.remove(audio)          # keep the disk clean: only the transcript is cached
        except OSError:
            pass


def fetch_captions(video: Video) -> list[Segment] | None:
    """Timestamped transcript segments, or None if every route fails.

    1. youtube-transcript-api   2. yt-dlp caption track   3. Whisper (only if WHISPER_FALLBACK)
    After YouTube answers 429 / IP blocked, the caption routes are skipped for
    CAPTION_COOLDOWN_SEC and Whisper is used straight away. Results are cached on disk.
    """
    global last_caption_error, last_source, _captions_blocked_until
    path = _cache_path(video.video_id)
    if path.exists():
        last_source = "cache"
        return [Segment(**s) for s in json.loads(path.read_text())["segments"]]
    errors = []
    routes = []
    if time.time() >= _captions_blocked_until:
        routes += [("captions", lambda: _captions_transcript_api(video.video_id)),
                   ("captions", lambda: _captions_ytdlp(video.video_id))]
    else:
        errors.append("captions skipped (YouTube cooling down)")
    if config.WHISPER_FALLBACK:
        routes.append(("whisper", lambda: _transcript_whisper(video)))
    for name, route in routes:
        try:
            segs = _clean(route())
            if segs:
                path.write_text(json.dumps({"video": asdict(video), "source": name,
                                            "segments": [asdict(s) for s in segs]}))
                last_caption_error, last_source = "", name
                return segs
            errors.append(f"{name}: empty")
        except Exception as e:  # noqa: BLE001  no captions, disabled, IP blocked, ...
            msg = f"{type(e).__name__}: {str(e).splitlines()[0][:100] if str(e) else ''}"
            errors.append(msg)
            if name == "captions" and any(w in msg.lower() for w in _BLOCK_WORDS):
                _captions_blocked_until = time.time() + config.CAPTION_COOLDOWN_SEC
    last_caption_error = " | ".join(errors)
    log.info("No transcript for %s: %s", video.video_id, last_caption_error)
    return None


def fetch_many(videos: list[Video], want: int) -> list[tuple[Video, list[Segment]]]:
    """Fetch captions in parallel; keep the first `want` videos (in search order) that have them."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_captions, videos))
    return [(v, s) for v, s in zip(videos, results) if s][:want]
