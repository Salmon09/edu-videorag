"""Headless Streamlit tests (streamlit.testing): demo mode, cached answers, question cap."""
import pytest
from streamlit.testing.v1 import AppTest

from src import config, rag


@pytest.fixture
def fake_ask(monkeypatch):
    calls = []

    def ask(question, video_id):
        calls.append(question)
        return {"question": question, "answer": "Answer [01:10].", "refused": False, "citations": [70],
                "sources": [{"start": 60, "end": 120, "text": "excerpt", "score": 0.8}],
                "best_score": 0.8, "latency_s": 0.1}
    monkeypatch.setattr(rag, "ask", ask)
    return calls


def run(demo, monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", demo)
    monkeypatch.setattr(config, "DEMO_MAX_QUESTIONS", 2)
    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()
    return at


def test_demo_mode_hides_ingest(fake_ask, monkeypatch):
    at = run(True, monkeypatch)
    assert not at.exception
    assert not [b for b in at.button if b.label == "Ingest"]
    assert "Public demo" in at.sidebar.info[0].value


def test_answer_is_cached_across_reruns(fake_ask, monkeypatch):
    at = run(False, monkeypatch)
    q = [t for t in at.text_input if t.label == "Your question"][0]
    q.input("What is MCP?").run()
    at.run()                                   # e.g. user changes "Jump to"
    assert fake_ask == ["What is MCP?"]
    assert "Answer [01:10]." in [m.value for m in at.markdown]


def test_demo_question_cap(fake_ask, monkeypatch):
    at = run(True, monkeypatch)
    for q in ["q one", "q two", "q three"]:
        [t for t in at.text_input if t.label == "Your question"][0].input(q).run()
    assert fake_ask == ["q one", "q two"]
    assert any("limit reached" in w.value for w in at.warning)
