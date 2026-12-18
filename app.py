"""Streamlit UI:  streamlit run app.py   — one question box, one short answer."""
import streamlit as st

from src import config
from src.ask_anything import ask_web

st.set_page_config(page_title="Edu-VideoRAG", page_icon="🎓", layout="centered")
st.title("🎓 Edu-VideoRAG")
st.caption("Ask any engineering or programming doubt. Short answer from lecture videos or the web.")

with st.form("ask"):
    q = st.text_input("Your question", placeholder="e.g. What is a deadlock in operating systems?")
    go = st.form_submit_button("Ask", type="primary")

key = f"ans_{q.strip().lower()}"
if go and q.strip() and key not in st.session_state:
    asked = st.session_state.get("asked", 0)
    if config.DEMO_MODE and asked >= config.DEMO_MAX_QUESTIONS:
        st.warning("Question limit reached for this visit. Thanks for trying it!")
        st.stop()
    st.session_state["asked"] = asked + 1
    with st.spinner("Finding the answer…"):
        try:
            st.session_state[key] = ask_web(q.strip())
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not answer right now: {e}")

r = st.session_state.get(key) if q.strip() else None
if r:
    with st.container(border=True):
        st.markdown(r["answer"])
        if not r["sources"] and r.get("why"):
            st.caption("Why: " + " · ".join(r["why"]))
        if r["sources"]:
            label = "From lecture videos" if r["via"] == "videos" else "From the web"
            links = " · ".join(f"[{i}. {s['title']}]({s['url']})" for i, s in enumerate(r["sources"], 1))
            st.caption(f"{label}: {links}")
