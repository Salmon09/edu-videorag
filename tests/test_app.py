"""Headless Streamlit tests: subject picker, question box, one answer block, demo cap."""
import pytest
from streamlit.testing.v1 import AppTest

from src import config, syllabus_qa


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def answer(q, code=None):
        calls.append((q, code))
        return {"question": q, "subject": code, "answer": "Mutual exclusion is needed [[1]](https://youtu.be/x).",
                "sources": [{"title": "Deadlock (Neso Academy, 01:00)", "url": "https://youtu.be/x"}],
                "unit": {"subject": "PCC203COM", "unit": "III", "unit_title": "x", "topic": "deadlock"},
                "refused": False, "best_score": 0.8, "latency_s": 1.2}
    monkeypatch.setattr(syllabus_qa, "answer", answer)
    return calls


def run(monkeypatch, demo=False):
    monkeypatch.setattr(config, "DEMO_MODE", demo)
    monkeypatch.setattr(config, "DEMO_MAX_QUESTIONS", 2)
    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()
    return at


def ask(at, q, subject=None):
    if subject:
        at.selectbox[0].set_value(subject)
    at.text_input[0].input(q)
    at.button[0].click().run()


def test_screen_is_subject_question_answer(fake, monkeypatch):
    at = run(monkeypatch)
    assert not at.exception and len(at.tabs) == 0 and len(at.sidebar) == 0
    assert at.selectbox[0].options[0] == "All subjects"
    ask(at, "Conditions for deadlock?", "PCC203COM")
    assert fake == [("Conditions for deadlock?", "PCC203COM")]
    assert "Mutual exclusion is needed" in " ".join(m.value for m in at.markdown)
    caps = " ".join(c.value for c in at.caption)
    assert "Unit III: Interprocess Communication and Deadlock" in caps and "Neso Academy" in caps


def test_same_question_is_not_asked_twice(fake, monkeypatch):
    at = run(monkeypatch)
    ask(at, "What is thrashing?")
    at.button[0].click().run()
    assert len(fake) == 1


def test_demo_question_cap(fake, monkeypatch):
    at = run(monkeypatch, demo=True)
    for q in ["q one", "q two", "q three"]:
        ask(at, q)
    assert [c[0] for c in fake] == ["q one", "q two"]
    assert any("limit reached" in w.value for w in at.warning)
