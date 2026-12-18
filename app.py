"""Streamlit UI:  streamlit run app.py"""
import json

import streamlit as st

from src import config
from src.chunking import fmt_ts
from src.ingest import ingest
from src.rag import ask
from src.summarize import summarize

st.set_page_config(page_title="Edu-VideoRAG", layout="wide")
st.title("🎓 Edu-VideoRAG")
st.caption("Lecture summarisation and doubt resolution with timestamped citations")


def known_videos() -> dict:
    vids = {}
    for p in sorted(config.TRANSCRIPT_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        vids[d["video_id"]] = d["source"]
    return vids


with st.sidebar:
    if config.DEMO_MODE:
        st.info("Public demo: ask questions about the lecture below. "
                "Adding new lectures is turned off here; run the app locally to ingest your own.")
        src = ""
    else:
        st.header("Add a lecture")
        src = st.text_input("YouTube URL or local file path")
        vid_name = st.text_input("Short ID (optional)", placeholder="e.g. dbms_lec3")
    if not config.DEMO_MODE and st.button("Ingest", disabled=not src):
        with st.status("Ingesting…", expanded=True) as status:
            try:
                info = ingest(src, vid_name or None, progress=st.write)
                status.update(label=f"Ingested {info['chunks']} chunks", state="complete")
            except Exception as e:  # noqa: BLE001  show the reason instead of a stack trace
                status.update(label="Ingest failed", state="error")
                st.error(str(e))

    videos = known_videos()
    if not videos:
        st.info("Ingest a lecture to begin.")
        st.stop()
    video_id = st.selectbox("Lecture", list(videos), format_func=lambda v: f"{v} — {videos[v][:40]}")

source = videos[video_id]
is_url = source.startswith("http")
ask_tab, sum_tab = st.tabs(["Ask a doubt", "Summary"])

with ask_tab:
    q = st.text_input("Your question")
    if q:
        # Cache per (lecture, question): changing "Jump to" reruns the script,
        # and should not call Gemini again or change the answer.
        key = f"ans_{video_id}_{q}"
        asked = st.session_state.setdefault("asked", 0)
        if key not in st.session_state and config.DEMO_MODE and asked >= config.DEMO_MAX_QUESTIONS:
            st.warning("Demo question limit reached for this session. Thanks for trying it!")
            st.stop()
        if key not in st.session_state:
            st.session_state["asked"] = asked + 1
            with st.spinner("Searching the lecture…"):
                st.session_state[key] = ask(q, video_id)
        r = st.session_state[key]
        st.markdown(r["answer"])
        st.caption(f"Retrieval score {r['best_score']:.2f} · {r['latency_s']} s")
        if r["citations"] and is_url:
            jump = st.selectbox("Jump to", r["citations"], format_func=fmt_ts)
            st.video(source, start_time=int(jump))
        with st.expander("Retrieved excerpts"):
            for h in r["sources"]:
                st.markdown(f"**[{fmt_ts(h['start'])}–{fmt_ts(h['end'])}]** "
                            f"(score {h['score']:.2f})  \n{h['text']}")

with sum_tab:
    if st.button("Generate summary", disabled=f"sum_{video_id}" in st.session_state):
        with st.spinner("Summarising chapters…"):
            st.session_state[f"sum_{video_id}"] = summarize(video_id)
    s = st.session_state.get(f"sum_{video_id}")
    if s:
        st.subheader("Overview")
        st.markdown(s["overview"])
        st.subheader("Chapters")
        for ch in s["chapters"]:
            st.markdown(f"**[{ch['ts']}]**  \n{ch['summary']}")
