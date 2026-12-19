"""The builder's transcript routes: captions first, Whisper only when enabled, cooldown after a 429."""
import time

from src import config, web_search
from src.chunking import Segment
from src.web_search import Video

V = Video("abcdefghijk", "Deadlock explained", "Neso Academy", 600)


def _setup(monkeypatch, tmp_path, captions, whisper=None, fallback=True):
    monkeypatch.setattr(config, "TRANSCRIPT_DIR", tmp_path)
    monkeypatch.setattr(config, "WHISPER_FALLBACK", fallback)
    monkeypatch.setattr(web_search, "_captions_blocked_until", 0.0)
    monkeypatch.setattr(web_search, "_captions_transcript_api", captions)
    monkeypatch.setattr(web_search, "_captions_ytdlp", captions)
    calls = []

    def fake_whisper(video):
        calls.append(video.video_id)
        if whisper is None:
            raise RuntimeError("whisper unavailable")
        return whisper

    monkeypatch.setattr(web_search, "_transcript_whisper", fake_whisper)
    return calls


def _blocked(_vid):
    raise RuntimeError("HTTP Error 429: Too Many Requests")


def test_captions_used_when_available(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, lambda vid: [Segment(0, 5, "a deadlock is")])
    assert web_search.fetch_captions(V)[0].text == "a deadlock is"
    assert web_search.last_source == "captions" and calls == []


def test_whisper_rescues_a_rate_limited_video(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, _blocked, whisper=[Segment(0, 5, "hello students")])
    segs = web_search.fetch_captions(V)
    assert segs[0].text == "hello students" and web_search.last_source == "whisper"
    assert calls == [V.video_id]
    assert web_search._captions_blocked_until > time.time()      # captions now cooling down
    assert (tmp_path / f"yt_{V.video_id}.json").exists()           # cached


def test_cooldown_skips_captions(monkeypatch, tmp_path):
    hits = []
    _setup(monkeypatch, tmp_path, lambda vid: hits.append(vid) or [Segment(0, 1, "x")],
           whisper=[Segment(0, 5, "from whisper")])
    monkeypatch.setattr(web_search, "_captions_blocked_until", time.time() + 600)
    assert web_search.fetch_captions(V)[0].text == "from whisper" and hits == []


def test_no_whisper_unless_enabled(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, _blocked, whisper=[Segment(0, 5, "x")], fallback=False)
    assert web_search.fetch_captions(V) is None and calls == []
    assert "429" in web_search.last_caption_error
