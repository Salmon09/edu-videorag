"""Ask anything: lecture videos first, web fallback. YouTube, Gemini, Pinecone are mocked."""
import json

import pytest

from src import ask_anything as aa, config, llm, store, web_search as ws
from src.chunking import Segment


def segs(topic, n=20, step=15.0):
    return [Segment(i * step, (i + 1) * step, f"{topic} part {i}") for i in range(n)]


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TRANSCRIPT_DIR", tmp_path)
    monkeypatch.setattr(config, "MIN_SCORE", 0.35)
    vids = [ws.Video("AAAAAAAAAAA", "Deadlock in OS", "Neso Academy", 900),
            ws.Video("BBBBBBBBBBB", "Deadlocks explained", "Gate Smashers", 700),
            ws.Video("CCCCCCCCCCC", "No captions here", "Someone", 600)]
    caps = {"AAAAAAAAAAA": segs("deadlock"), "BBBBBBBBBBB": segs("mutual exclusion"), "CCCCCCCCCCC": None}
    monkeypatch.setattr(aa, "search_videos", lambda q: vids)
    monkeypatch.setattr(ws, "fetch_captions", lambda v: caps[v.video_id])

    db, calls = {}, {"embed_docs": 0, "generate": 0, "web": 0}
    state = {"score": 0.8, "answer": "Processes wait forever [S2]. It needs mutual exclusion [S1, S2]."}

    def embed(texts, task=""):
        calls["embed_docs"] += task == "RETRIEVAL_DOCUMENT"
        return [[0.1] for _ in texts]
    monkeypatch.setattr(llm, "embed", embed)
    monkeypatch.setattr(store, "has_vector", lambda vid, ns: vid in db)

    def upsert(chunks, vectors, namespace=None, extra=None):
        for c in chunks:
            db[c.chunk_id] = {"id": c.chunk_id, "video_id": c.video_id, "start": c.start,
                              "end": c.end, "text": c.text, **(extra or {})}
    monkeypatch.setattr(store, "upsert_chunks", upsert)
    monkeypatch.setattr(store, "query_videos", lambda vec, ids, k, namespace=None: [
        {**h, "score": state["score"]} for h in [v for v in db.values() if v["video_id"] in ids][:k]])

    def generate(prompt, system=None, temperature=0.2):
        calls["generate"] += 1
        return state["answer"]
    monkeypatch.setattr(llm, "generate", generate)

    def generate_web(prompt, system=None):
        calls["web"] += 1
        return state.get("web", ("A deadlock is a circular wait.",
                                 [{"title": "GeeksforGeeks", "url": "https://example.org/deadlock"}]))
    monkeypatch.setattr(llm, "generate_web", generate_web)
    return {"db": db, "calls": calls, "state": state}


def test_answer_from_videos_links_to_the_moment(world):
    r = aa.ask_web("What is a deadlock?")
    assert r["via"] == "videos" and not r["refused"] and world["calls"]["web"] == 0
    # [S2] -> [1], [S1, S2] -> [2] [1]; each link opens the video at that second
    assert r["answer"].startswith("Processes wait forever [[1]](https://www.youtube.com/watch?v=")
    assert "[S" not in r["answer"]
    assert len(r["sources"]) == 2 and "&t=" in r["sources"][0]["url"]
    assert r["sources"][0]["title"].startswith("Deadlock in OS (Neso Academy, ")


def test_videos_are_embedded_once_and_reused(world):
    aa.ask_web("What is a deadlock?")
    aa.ask_web("Conditions for deadlock?")
    assert world["calls"]["embed_docs"] == 2


def test_weak_video_match_falls_back_to_web(world):
    world["state"]["score"] = 0.1
    r = aa.ask_web("What is Kubernetes?")
    assert r["via"] == "web" and r["sources"][0]["title"] == "GeeksforGeeks"
    assert world["calls"]["generate"] == 0


def test_youtube_blocked_falls_back_to_web(world, monkeypatch):
    def blocked(q):
        raise RuntimeError("403 from YouTube")
    monkeypatch.setattr(aa, "search_videos", blocked)
    r = aa.ask_web("What is a deadlock?")
    assert r["via"] == "web" and not r["refused"]


def test_nothing_reliable_found(world):
    world["state"]["score"] = 0.1
    world["state"]["web"] = ("Some text without sources", [])
    r = aa.ask_web("asdfghjkl")
    assert r["refused"] and r["answer"] == aa.NOT_FOUND and r["sources"] == []


def test_invented_source_tags_are_dropped(world):
    world["state"]["answer"] = "Something [S9] and real [S1]."
    r = aa.ask_web("What is a deadlock?")
    assert r["answer"].startswith("Something and real [[1]](") and len(r["sources"]) == 1


def test_cited_tags_parsing():
    assert aa.cited_tags("a [S3] b [S1, S3] c [S2,S4] [12:30]") == [3, 1, 2, 4]


@pytest.mark.parametrize("dur,keep", [(30, False), (600, True), (0, True), (20000, False)])
def test_shorts_and_long_streams_are_skipped(dur, keep):
    assert ws._keep(ws.Video("AAAAAAAAAAA", "t", "c", dur)) is keep


def test_iso_duration():
    assert ws._iso_duration("PT1H2M3S") == 3723 and ws._iso_duration("PT45S") == 45


def test_fetch_captions_caches_and_survives_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TRANSCRIPT_DIR", tmp_path)
    import youtube_transcript_api

    class Snip:
        def __init__(self, s, d, t):
            self.start, self.duration, self.text = s, d, t

    class Api:
        calls = 0

        def fetch(self, vid, languages):
            Api.calls += 1
            if vid == "XXXXXXXXXXX":
                raise RuntimeError("TranscriptsDisabled")
            return type("F", (), {"snippets": [Snip(0, 2, "hello\nworld"), Snip(2, 1, "[Music]")]})()
    monkeypatch.setattr(youtube_transcript_api, "YouTubeTranscriptApi", Api)
    v = ws.Video("DDDDDDDDDDD", "t", "c", 300)
    assert [s.text for s in ws.fetch_captions(v)] == ["hello world"]
    assert ws.fetch_captions(v) and Api.calls == 1
    assert json.loads((tmp_path / "yt_DDDDDDDDDDD.json").read_text())["video"]["title"] == "t"
    assert ws.fetch_captions(ws.Video("XXXXXXXXXXX", "t", "c", 300)) is None


def test_reasons_are_reported_when_nothing_found(world, monkeypatch):
    def blocked(q):
        raise RuntimeError("HTTP 403 from YouTube")

    def web_down(prompt, system=None):
        raise RuntimeError("Search grounding is not supported")
    monkeypatch.setattr(aa, "search_videos", blocked)
    monkeypatch.setattr(llm, "generate_web", web_down)
    r = aa.ask_web("What is a deadlock?")
    assert r["refused"]
    assert r["why"][0].startswith("videos: search failed (RuntimeError: HTTP 403")
    assert r["why"][1] == "web: RuntimeError: Search grounding is not supported"


def test_web_search_tries_next_model(monkeypatch):
    from types import SimpleNamespace as NS
    monkeypatch.setattr(config, "WEB_LLM_MODELS", ["bad-model", "good-model"])
    tried = []

    def gen(model, contents, config):
        tried.append(model)
        if model == "bad-model":
            raise ValueError("tool not supported")
        web = NS(uri="https://x.org", title="X", domain="x.org")
        return NS(text="Answer.", candidates=[NS(grounding_metadata=NS(grounding_chunks=[NS(web=web)]))])
    monkeypatch.setattr(llm, "_client", lambda: NS(models=NS(generate_content=gen)))
    text, sources = llm.generate_web("q")
    assert tried == ["bad-model", "good-model"] and sources == [{"title": "X", "url": "https://x.org"}]
