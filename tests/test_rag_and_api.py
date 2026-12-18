"""RAG, ingest and API behaviour with Gemini and Pinecone mocked out (no keys, no network)."""
import json

import pytest
from fastapi.testclient import TestClient

from src import config, ingest as ingest_mod, llm, rag, store
from src.chunking import Segment


@pytest.fixture
def fake_backend(monkeypatch, tmp_path):
    """In-memory vector store + deterministic LLM."""
    monkeypatch.setattr(config, "TRANSCRIPT_DIR", tmp_path)
    db: dict[str, dict] = {}  # namespace -> {id: item}
    calls = {"generate": 0}

    monkeypatch.setattr(llm, "embed", lambda texts, task="": [[float(len(t))] for t in texts])
    monkeypatch.setattr(store, "clear_video", lambda vid: db.pop(vid, None))

    def upsert(chunks, vectors):
        ns = db.setdefault(chunks[0].video_id, {})
        for c in chunks:
            ns[c.chunk_id] = {"id": c.chunk_id, "start": c.start, "end": c.end, "text": c.text}
    monkeypatch.setattr(store, "upsert_chunks", upsert)

    state = {"score": 0.9}

    def query(vector, video_id, top_k):
        items = list(db.get(video_id, {}).values())[:top_k]
        return [{**it, "score": state["score"]} for it in items]
    monkeypatch.setattr(store, "query", query)

    def generate(prompt, system=None, temperature=0.2):
        calls["generate"] += 1
        return "A foreign key references another table [01:00]."
    monkeypatch.setattr(llm, "generate", generate)
    return {"db": db, "calls": calls, "state": state, "dir": tmp_path}


def write_transcript(directory, video_id, n_segments, seg_len=10):
    segs = [{"start": i * seg_len, "end": (i + 1) * seg_len, "text": f"part {i}"} for i in range(n_segments)]
    (directory / f"{video_id}.json").write_text(json.dumps(
        {"video_id": video_id, "source": "local.mp4", "segments": segs}))


# ── ingest ───────────────────────────────────────────────────
@pytest.mark.parametrize("bad", ["../../etc/passwd", "a b", "", "x" * 65, "-lead"])
def test_unsafe_video_ids_are_rejected(bad):
    with pytest.raises(ValueError):
        ingest_mod.validate_video_id(bad)


def test_reingest_with_bigger_chunks_drops_stale_vectors(fake_backend, monkeypatch):
    write_transcript(fake_backend["dir"], "lec", 60)          # 10 minutes of transcript
    monkeypatch.setattr(config, "CHUNK_SEC", 60)
    first = ingest_mod.ingest("local.mp4", "lec", progress=lambda *_: None)
    monkeypatch.setattr(config, "CHUNK_SEC", 300)
    second = ingest_mod.ingest("local.mp4", "lec", progress=lambda *_: None)
    assert second["chunks"] < first["chunks"]
    assert len(fake_backend["db"]["lec"]) == second["chunks"]  # no leftovers from the first run


def test_ingest_without_speech_explains_itself(fake_backend):
    write_transcript(fake_backend["dir"], "silent", 0)
    with pytest.raises(ValueError, match="No speech"):
        ingest_mod.ingest("x.mp4", "silent", progress=lambda *_: None)


# ── rag ──────────────────────────────────────────────────────
def test_ask_answers_with_citations(fake_backend):
    write_transcript(fake_backend["dir"], "lec", 12)
    ingest_mod.ingest("local.mp4", "lec", progress=lambda *_: None)
    out = rag.ask("What is a foreign key?", "lec")
    assert not out["refused"] and out["citations"] == [60]
    assert [h["start"] for h in out["sources"]] == sorted(h["start"] for h in out["sources"])


def test_weak_retrieval_refuses_without_calling_the_llm(fake_backend):
    write_transcript(fake_backend["dir"], "lec", 12)
    ingest_mod.ingest("local.mp4", "lec", progress=lambda *_: None)
    fake_backend["state"]["score"] = config.MIN_SCORE - 0.01
    out = rag.ask("Who won the 2011 World Cup?", "lec")
    assert out["refused"] and out["answer"] == rag.NOT_COVERED
    assert fake_backend["calls"]["generate"] == 0


# ── api ──────────────────────────────────────────────────────
def test_api_status_codes(fake_backend):
    import api
    client = TestClient(api.app)
    assert client.get("/summary/never_ingested").status_code == 404
    assert client.post("/ask", json={"video_id": "../x", "question": "hi there"}).status_code == 400
    assert client.post("/ingest", json={"source": "x.mp4", "video_id": "bad id"}).status_code == 400

    write_transcript(fake_backend["dir"], "lec", 12)
    assert client.post("/ingest", json={"source": "local.mp4", "video_id": "lec"}).status_code == 200
    r = client.post("/ask", json={"video_id": "lec", "question": "What is a foreign key?"})
    assert r.status_code == 200 and r.json()["citations"] == [60]
