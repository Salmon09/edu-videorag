"""Streamlit UI:  streamlit run app.py  — pick a subject, ask, get a short answer."""
import streamlit as st
import streamlit.components.v1 as components

from src import config
from src.library import subjects
from src.chunking import fmt_ts
from src import agent
from src.syllabus_qa import answer, embed_url

st.set_page_config(page_title="Edu-VideoRAG · SPPU", page_icon="🎓", layout="centered")
st.title("🎓 Edu-VideoRAG")
st.caption("SPPU Computer Engineering (2024 pattern). Ask a syllabus doubt and get a short answer "
           "from lecture videos, with a link to the exact moment.")

SUBJECTS = {s["code"]: f"{s['name']} ({s['semester']})" for s in subjects()}
UNITS = {(s["code"], u["unit"]): u["title"] for s in subjects() for u in s["units"]}

with st.form("ask"):
    code = st.selectbox("Subject", [None, *SUBJECTS],
                        format_func=lambda c: "All subjects" if c is None else SUBJECTS[c])
    q = st.text_input("Your question", placeholder="e.g. What are the necessary conditions for deadlock?")
    use_agent = st.toggle("🤖 Study agent", value=True,
                          help="The agent plans its own searches (rephrases, checks the syllabus, "
                               "suggests outside videos). Off = one direct library search.")
    go = st.form_submit_button("Ask", type="primary")

key = f"ans_{'agent' if use_agent else 'rag'}_{code}_{q.strip().lower()}"
if go and q.strip() and key not in st.session_state:
    asked = st.session_state.get("asked", 0)
    if config.DEMO_MODE and asked >= config.DEMO_MAX_QUESTIONS:
        st.warning("Question limit reached for this visit. Thanks for trying it!")
        st.stop()
    st.session_state["asked"] = asked + 1
    with st.spinner("Looking through the lectures…"):
        try:
            st.session_state[key] = agent.answer(q.strip(), code) if use_agent else answer(q.strip(), code)
        except Exception as e:  # noqa: BLE001  agent failed -> fall back to the direct RAG path
            try:
                st.session_state[key] = answer(q.strip(), code)
                st.caption(f"Study agent unavailable ({str(e)[:80]}); used direct search instead.")
            except Exception as e2:  # noqa: BLE001
                st.error(f"Could not answer right now: {e2}")

r = st.session_state.get(key) if q.strip() else None
if r:
    with st.container(border=True):
        st.markdown(r["answer"])
        if r["unit"]:
            u = r["unit"]
            st.caption(f"{SUBJECTS.get(u['subject'], u['subject'])} · Unit {u['unit']}: "
                       f"{UNITS.get((u['subject'], u['unit']), u.get('unit_title', ''))}")
        if r["sources"]:
            st.caption("Lectures: " + " · ".join(
                f"[{i}. {s['title']}]({s['url']})" for i, s in enumerate(r["sources"], 1)))
            # Play just the part that answers the question; the student can widen or trim it.
            n = 1
            if len(r["sources"]) > 1:
                n = st.radio("Clip", range(1, len(r["sources"]) + 1), horizontal=True,
                             format_func=lambda i: f"Clip {i}", key=f"clip_{key}")
            s = r["sources"][n - 1]
            lo, hi = max(0, s["start"] - 120), s["end"] + 120
            start, end = st.slider("Play from → to", lo, hi, (s["start"], s["end"]),
                                   format="%d s", key=f"range_{key}_{n}",
                                   help="Drag to start earlier or stop later.")
            st.caption(f"Playing {fmt_ts(start)} → {fmt_ts(end)} ({end - start} s)")
            components.iframe(embed_url(s["yt_id"], start, end), height=315)
        elif r["refused"]:
            st.caption("Try rephrasing, or choose the right subject. Only SPPU syllabus topics are covered.")
            if r.get("web_videos"):
                st.caption("Outside videos you could watch: " + " · ".join(
                    f"[{v['title']}]({v['url']})" for v in r["web_videos"]))
    if r.get("trace"):
        with st.expander(f"🔧 How the agent worked: {len(r['trace'])} tool calls · "
                         f"{r['steps']} steps · {r.get('latency_s', 0)} s"):
            for t in r["trace"]:
                st.markdown(f"**{t['step']}.** {t['summary']}  `{t['ms']} ms`")
