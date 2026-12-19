"""Headless Streamlit tests: subject picker, question box, one answer block, demo cap."""
import pytest
from streamlit.testing.v1 import AppTest

from src import agent, config, syllabus_qa


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def answer(q, code=None):
        calls.append((q, code))
        return {"question": q, "subject": code, "answer": "Mutual exclusion is needed [[1]](https://youtu.be/x).",
                "sources": [{"title": "Deadlock (Neso Academy, 01:00)", "url": "https://youtu.be/x",
                             "yt_id": "NESO0000001", "start": 60, "end": 105},
                            {"title": "Deadlock 2 (Gate Smashers, 03:00)", "url": "https://youtu.be/y",
                             "yt_id": "GATE0000001", "start": 180, "end": 225}],
                "unit": {"subject": "PCC203COM", "unit": "III", "unit_title": "x", "topic": "deadlock"},
                "refused": False, "best_score": 0.8, "latency_s": 1.2}
    monkeypatch.setattr(syllabus_qa, "answer", answer)

    def agent_answer(q, code=None):     # the agent path returns the same shape plus a trace
        r = answer(q, code)
        r.update(mode="agent", steps=2, trace=[{"step": 1, "tool": "search_lectures", "args": {"query": q},
                                                "summary": "Searched lectures: 2 passages, best match 0.80",
                                                "ms": 120}])
        return r
    monkeypatch.setattr(agent, "answer", agent_answer)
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


def test_clip_plays_from_start_to_end_and_can_be_adjusted(fake, monkeypatch):
    at = run(monkeypatch)
    ask(at, "Conditions for deadlock?", "PCC203COM")
    assert at.slider[0].value == (60, 105)
    assert any("Playing 01:00 → 01:45" in c.value for c in at.caption)
    at.slider[0].set_value((30, 150)).run()                 # student widens the clip
    assert any("Playing 00:30 → 02:30 (120 s)" in c.value for c in at.caption)
    at.radio[0].set_value(2).run()                          # switch to the second lecture
    assert at.slider[0].value == (180, 225)
    assert len(fake) == 1                                   # no new Gemini call for any of this


def test_agent_toggle_shows_trace_and_can_be_switched_off(monkeypatch, fake):
    at = run(monkeypatch)
    assert at.toggle[0].value is True
    at.text_input[0].input("What is deadlock?")
    at.button[0].click().run()
    assert any("How the agent worked" in e.label for e in at.expander)
    at.toggle[0].set_value(False)
    at.button[0].click().run()
    assert len(fake) == 2 and not any("How the agent worked" in e.label for e in at.expander)


def test_agent_failure_falls_back_to_direct_search(monkeypatch, fake):
    def boom(q, code=None):
        raise RuntimeError("quota")
    monkeypatch.setattr(agent, "answer", boom)
    at = run(monkeypatch)
    at.text_input[0].input("What is deadlock?")
    at.button[0].click().run()
    assert "Mutual exclusion" in at.markdown[0].value
    assert any("used direct search" in c.value for c in at.caption)
