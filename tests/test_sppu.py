"""SPPU library: syllabus file, builder, answering. YouTube, Gemini and Pinecone are mocked."""
import json

import pytest

from src import config, library, llm, store, syllabus_qa as qa, web_search as ws
from src.chunking import Segment


# ── syllabus file ─────────────────────────────────────────────
def test_syllabus_has_four_subjects_with_five_units_each():
    subs = library.subjects()
    assert [s["code"] for s in subs] == ["PCC201COM", "PCC203COM", "PCC251COM", "PCC302COM"]
    for s in subs:
        assert [u["unit"] for u in s["units"]] == ["I", "II", "III", "IV", "V"]
        assert all(u["topics"] for u in s["units"])
    assert len(library.iter_topics(["PCC203COM"])) == sum(len(u["topics"]) for u in subs[1]["units"])


def test_eval_questions_reference_real_units():
    units = {(s["code"], u["unit"]) for s in library.subjects() for u in s["units"]}
    rows = [json.loads(l) for l in open("eval/sppu_questions.jsonl") if l.strip()]
    assert all(r["unit"] is None or (r["subject"], r["unit"]) in units for r in rows)
    assert sum(r["unit"] is None for r in rows) >= 4


# ── fake world ────────────────────────────────────────────────
@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CAPTION_DELAY_SEC", 0)
    monkeypatch.setattr(config, "TRANSCRIPT_DIR", tmp_path)
    monkeypatch.setattr(config, "LIBRARY_MANIFEST", tmp_path / "library" / "manifest.json")
    monkeypatch.setattr(config, "MIN_SCORE", 0.35)
    db, calls, state = {}, {"search": 0, "embed_docs": 0, "generate": 0}, {"score": 0.8}

    def search(q, n=None):
        calls["search"] += 1
        return [ws.Video("RANDOM00001", f"{q} random", "Random Channel", 600),
                ws.Video("NESO0000001", f"{q} by Neso", "Neso Academy", 700),
                ws.Video("NOCAPS00001", "no captions", "Jenny's Lectures CS IT", 500)]
    monkeypatch.setattr(library, "search_videos", search)
    monkeypatch.setattr(library, "fetch_captions", lambda v: None if v.video_id == "NOCAPS00001"
                        else [Segment(i * 15.0, i * 15.0 + 15, f"{v.title} part {i}") for i in range(12)])

    def embed(texts, task=""):
        calls["embed_docs"] += task == "RETRIEVAL_DOCUMENT"
        return [[0.1] for _ in texts]
    monkeypatch.setattr(llm, "embed", embed)

    def upsert(chunks, vectors, namespace=None, extra=None):
        for c in chunks:
            db[c.chunk_id] = {"id": c.chunk_id, "video_id": c.video_id, "start": c.start,
                              "end": c.end, "text": c.text, **(extra or {})}
    monkeypatch.setattr(store, "upsert_chunks", upsert)

    def query(vec, top_k, namespace, flt=None):
        rows = [r for r in db.values() if not flt or r["subject"] == flt["subject"]]
        return [{**r, "score": state["score"]} for r in rows[:top_k]]
    monkeypatch.setattr(store, "query_filtered", query)

    def generate(prompt, system=None, temperature=0.2):
        calls["generate"] += 1
        state["prompt"] = prompt
        return state.get("answer", "A deadlock needs mutual exclusion [S1]. Also hold and wait [S2, S1].")
    monkeypatch.setattr(llm, "generate", generate)
    return {"db": db, "calls": calls, "state": state}


# ── builder ───────────────────────────────────────────────────
def test_build_prefers_trusted_channels_and_skips_captionless(world):
    stats = library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    m = library.load_manifest()
    first = m["topics"]["PCC203COM|I|operating system functions and objectives"]
    assert first == ["NESO0000001"]                       # trusted channel chosen over the random one
    assert "NOCAPS00001" not in m["videos"]
    assert stats["missing"] == [] and stats["videos_added"] == 1   # same video reused for later topics
    chunk = next(iter(world["db"].values()))
    assert chunk["subject"] == "PCC203COM" and chunk["unit"] == "I" and chunk["channel"] == "Neso Academy"


def test_build_resumes_without_redoing_work(world):
    library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    searches = world["calls"]["search"]
    stats = library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    assert world["calls"]["search"] == searches and stats["skipped"] == stats["topics"]


def test_build_tops_up_to_more_videos_per_topic(world):
    library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    library.build(["PCC203COM"], per_topic=2, progress=lambda *_: None)
    m = library.load_manifest()
    assert m["topics"]["PCC203COM|I|operating system functions and objectives"] == ["NESO0000001", "RANDOM00001"]


# ── answering ─────────────────────────────────────────────────
def test_answer_cites_moments_and_names_the_unit(world):
    library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    r = qa.answer("What are the conditions for deadlock?", "PCC203COM")
    assert not r["refused"] and "[S" not in r["answer"]
    assert r["answer"].startswith("A deadlock needs mutual exclusion [[1]](https://www.youtube.com/watch?v=NESO0000001&t=")
    assert r["unit"]["subject"] == "PCC203COM" and r["unit"]["unit"] == "I"
    assert len(r["sources"]) == 2 and "Neso Academy" in r["sources"][0]["title"]
    src = r["sources"][0]
    assert src["yt_id"] == "NESO0000001" and src["end"] > src["start"]
    assert qa.embed_url(src["yt_id"], 60, 105) == "https://www.youtube.com/embed/NESO0000001?start=60&end=105&rel=0"


def test_subject_filter_is_applied(world):
    library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    r = qa.answer("What is 3NF?", "PCC251COM")        # nothing indexed for DBMS
    assert r["refused"] and r["answer"] == qa.NOT_COVERED and world["calls"]["generate"] == 0


def test_out_of_syllabus_question_is_refused(world):
    library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    world["state"]["score"] = 0.1
    r = qa.answer("Who won the 2011 World Cup?", "PCC203COM")
    assert r["refused"] and world["calls"]["generate"] == 0


def test_model_saying_not_covered_or_inventing_tags_is_refused(world):
    library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    world["state"]["answer"] = qa.NOT_COVERED
    assert qa.answer("q?", "PCC203COM")["refused"]
    world["state"]["answer"] = "Made up [S99]."
    assert qa.answer("q?", "PCC203COM")["refused"]


def test_cited_tags_parsing():
    assert qa.cited_tags("a [S3] b [S1, S3] c [S2,S4] [12:30]") == [3, 1, 2, 4]


# ── web_search helpers (used by the builder) ─────────────────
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
    monkeypatch.setattr(ws, "_captions_ytdlp", lambda vid: (_ for _ in ()).throw(LookupError("none")))
    v = ws.Video("DDDDDDDDDDD", "t", "c", 300)
    assert [s.text for s in ws.fetch_captions(v)] == ["hello world"]
    assert ws.fetch_captions(v) and Api.calls == 1
    assert ws.fetch_captions(ws.Video("XXXXXXXXXXX", "t", "c", 300)) is None


def test_build_stops_when_youtube_refuses_and_retries_later(world, monkeypatch):
    monkeypatch.setattr(config, "MAX_EMPTY_TOPICS", 3)
    monkeypatch.setattr(library, "fetch_captions", lambda v: None)     # YouTube refusing everything
    stats = library.build(["PCC203COM"], per_topic=1, progress=lambda *_: None)
    assert stats["stopped_early"] and len(stats["missing"]) == 3
    assert library.load_manifest()["topics"] == {}                     # nothing marked as done


def test_caption_fallback_uses_ytdlp_when_first_route_is_blocked(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TRANSCRIPT_DIR", tmp_path)

    def blocked(vid):
        raise RuntimeError("IpBlocked: YouTube is blocking requests from your IP")
    monkeypatch.setattr(ws, "_captions_transcript_api", blocked)
    monkeypatch.setattr(ws, "_captions_ytdlp", lambda vid: ws._parse_json3({"events": [
        {"tStartMs": 1000, "dDurationMs": 2500, "segs": [{"utf8": "deadlock "}, {"utf8": "means"}]},
        {"tStartMs": 3500, "dDurationMs": 1000, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 4500, "dDurationMs": 1000, "segs": [{"utf8": "[Music]"}]}]}))
    segs = ws.fetch_captions(ws.Video("EEEEEEEEEEE", "t", "c", 300))
    assert [(s.start, s.end, s.text) for s in segs] == [(1.0, 3.5, "deadlock means")]
    assert ws.last_caption_error == ""


def test_caption_failure_reason_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TRANSCRIPT_DIR", tmp_path)
    monkeypatch.setattr(config, "WHISPER_FALLBACK", False)
    monkeypatch.setattr(ws, "_captions_blocked_until", 0.0)

    def blocked(vid):
        raise RuntimeError("IpBlocked")

    def none(vid):
        raise LookupError("no English or Hindi captions")
    monkeypatch.setattr(ws, "_captions_transcript_api", blocked)
    monkeypatch.setattr(ws, "_captions_ytdlp", none)
    assert ws.fetch_captions(ws.Video("FFFFFFFFFFF", "t", "c", 300)) is None
    assert "IpBlocked" in ws.last_caption_error and "no English" in ws.last_caption_error


def test_embed_quota_pauses_instead_of_crashing(monkeypatch, tmp_path):
    from src import library as lib
    monkeypatch.setattr(lib.time, "sleep", lambda s: None)

    def refuse(texts, task=None):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")
    monkeypatch.setattr(lib.llm, "embed", refuse)
    import pytest
    with pytest.raises(lib.EmbedQuotaError):
        lib._embed_with_retry(["a"])
