"""Headless Streamlit tests: one question box, one answer block, demo cap."""
import pytest
from streamlit.testing.v1 import AppTest

from src import ask_anything as aa, config


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def ask_web(q, progress=None):
        calls.append(q)
        return {"question": q, "answer": "Processes wait forever [[1]](https://youtu.be/x).",
                "sources": [{"title": "Deadlock in OS (Neso, 01:00)", "url": "https://youtu.be/x"}],
                "via": "videos", "refused": False, "latency_s": 2.1}
    monkeypatch.setattr(aa, "ask_web", ask_web)
    return calls


def run(monkeypatch, demo=False):
    monkeypatch.setattr(config, "DEMO_MODE", demo)
    monkeypatch.setattr(config, "DEMO_MAX_QUESTIONS", 2)
    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()
    return at


def ask(at, q):
    at.text_input[0].input(q)
    at.button[0].click().run()


def test_only_question_box_and_answer_block(fake, monkeypatch):
    at = run(monkeypatch)
    assert not at.exception
    assert len(at.text_input) == 1 and len(at.tabs) == 0 and len(at.sidebar) == 0
    ask(at, "What is a deadlock?")
    assert "Processes wait forever" in " ".join(m.value for m in at.markdown)
    assert "From lecture videos" in at.caption[-1].value


def test_same_question_is_not_asked_twice(fake, monkeypatch):
    at = run(monkeypatch)
    ask(at, "What is a deadlock?")
    at.button[0].click().run()
    assert fake == ["What is a deadlock?"]


def test_demo_question_cap(fake, monkeypatch):
    at = run(monkeypatch, demo=True)
    for q in ["q one", "q two", "q three"]:
        ask(at, q)
    assert fake == ["q one", "q two"]
    assert any("limit reached" in w.value for w in at.warning)
