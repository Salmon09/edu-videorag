"""Build the SPPU lecture library: syllabus topics -> lecture videos -> captions -> Pinecone.

Run on a laptop (YouTube blocks most cloud servers):  python scripts/build_library.py
The live app only reads this library, so it never has to reach YouTube.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Callable

from . import config, llm, store
from .chunking import chunk_segments
from . import web_search
from .web_search import Video, fetch_captions, search_videos

log = logging.getLogger(__name__)


@dataclass
class Topic:
    subject_code: str
    subject: str
    unit: str
    unit_title: str
    topic: str


def load_syllabus() -> dict:
    return json.loads(config.SYLLABUS_FILE.read_text(encoding="utf-8"))


def subjects() -> list[dict]:
    return load_syllabus()["subjects"]


def iter_topics(subject_codes: list[str] | None = None) -> list[Topic]:
    out = []
    for s in subjects():
        if subject_codes and s["code"] not in subject_codes:
            continue
        for u in s["units"]:
            for t in u["topics"]:
                out.append(Topic(s["code"], s["name"], u["unit"], u["title"], t))
    return out


def load_manifest() -> dict:
    p = config.LIBRARY_MANIFEST
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"topics": {}, "videos": {}}


def save_manifest(m: dict) -> None:
    config.LIBRARY_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    config.LIBRARY_MANIFEST.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")


def topic_key(t: Topic) -> str:
    return f"{t.subject_code}|{t.unit}|{t.topic}"


def rank_videos(videos: list[Video]) -> list[Video]:
    """Trusted teaching channels first, keeping YouTube's relevance order otherwise."""
    trusted = [v for v in videos if v.channel.strip().lower() in config.TRUSTED_CHANNELS]
    return trusted + [v for v in videos if v not in trusted]


def index_video(video: Video, segments, topic: Topic) -> int:
    vid = f"yt_{video.video_id}"
    chunks = chunk_segments(segments, vid, config.WEB_CHUNK_SEC, 5.0)
    if not chunks:
        return 0
    vectors = _embed_with_retry([c.text for c in chunks])
    store.upsert_chunks(chunks, vectors, namespace=store.SYLLABUS_NAMESPACE, extra={
        "yt_id": video.video_id, "title": video.title[:200], "channel": video.channel[:100],
        "subject": topic.subject_code, "unit": topic.unit, "unit_title": topic.unit_title[:120],
        "topic": topic.topic})
    return len(chunks)


class EmbedQuotaError(RuntimeError):
    """Gemini kept refusing embeddings (free-tier quota). The build pauses instead of crashing."""


def _is_quota(e: Exception) -> bool:
    s = str(e)
    return "429" in s or "RESOURCE_EXHAUSTED" in s or "quota" in s.lower()


def _embed_with_retry(texts: list[str], tries: int = 6) -> list[list[float]]:
    for i in range(tries):
        try:
            return llm.embed(texts, task="RETRIEVAL_DOCUMENT")
        except Exception as e:  # noqa: BLE001  free-tier rate limits (429)
            if not _is_quota(e):
                raise
            if i == tries - 1:
                raise EmbedQuotaError(str(e).splitlines()[0][:200]) from e
            wait = min(30 * (i + 1), 120)
            print(f"   Gemini rate limit, waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def build(subject_codes: list[str] | None = None, per_topic: int | None = None,
          progress: Callable[[str], None] = print) -> dict:
    """Index `per_topic` captioned lecture videos for every topic. Safe to re-run: done topics are skipped."""
    per_topic = per_topic or config.VIDEOS_PER_TOPIC
    m = load_manifest()
    topics = iter_topics(subject_codes)
    stats = {"topics": len(topics), "skipped": 0, "videos_added": 0, "chunks": 0, "missing": [],
             "stopped_early": False}
    empty_streak = 0
    for n, t in enumerate(topics, 1):
        key = topic_key(t)
        if len(m["topics"].get(key, [])) >= per_topic:
            stats["skipped"] += 1
            continue
        progress(f"[{n}/{len(topics)}] {t.subject} · Unit {t.unit} · {t.topic}")
        try:
            candidates = rank_videos(search_videos(f"{t.topic} {t.subject}", n=per_topic + 3))
        except Exception as e:  # noqa: BLE001
            progress(f"   search failed: {e}")
            stats["missing"].append(key)
            continue
        have = m["topics"].setdefault(key, [])
        for v in candidates:
            if len(have) >= per_topic:
                break
            if v.video_id in have:
                continue
            if v.video_id in m["videos"]:            # already indexed for another topic: just link it
                have.append(v.video_id)
                continue
            if (config.CAPTION_DELAY_SEC and not web_search._cache_path(v.video_id).exists()
                    and time.time() >= web_search._captions_blocked_until):
                time.sleep(config.CAPTION_DELAY_SEC)     # be gentle: YouTube throttles bursts
            segs = fetch_captions(v)
            if not segs:
                continue
            try:
                chunks = index_video(v, segs, t)
            except EmbedQuotaError as e:
                # The transcript is cached on disk, so nothing is lost: pause and resume later.
                progress(f"   Gemini embedding quota reached ({e}). Pausing; the transcript is saved.")
                stats["stopped_early"] = True
                stats["quota"] = True
                break
            if not chunks:
                continue
            m["videos"][v.video_id] = {"title": v.title, "channel": v.channel, "subject": t.subject_code,
                                       "unit": t.unit, "topic": t.topic, "chunks": chunks}
            have.append(v.video_id)
            stats["videos_added"] += 1
            stats["chunks"] += chunks
            via = " via Whisper" if web_search.last_source == "whisper" else ""
            progress(f"   + {v.channel}: {v.title[:70]} ({chunks} chunks{via})")
        if stats.get("quota"):
            if not have:
                m["topics"].pop(key, None)
            save_manifest(m)
            break
        if not have:
            stats["missing"].append(key)
            if web_search.last_caption_error:
                progress(f"   no captions: {web_search.last_caption_error[:200]}")
            m["topics"].pop(key, None)                   # leave it to be retried next run
            empty_streak += 1
        else:
            empty_streak = 0
        save_manifest(m)   # after every topic, so an interrupted run loses nothing
        if empty_streak >= config.MAX_EMPTY_TOPICS:
            stats["stopped_early"] = True
            progress(f"\n{empty_streak} topics in a row got no captions: YouTube is probably "
                     "rate-limiting this network. Wait 30-60 minutes and run the same command again; "
                     "finished topics are skipped.")
            break
    return stats
