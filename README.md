# Edu-VideoRAG

**Ask any engineering or programming doubt and get a short answer from lecture videos, or from the web.**

For engineering students, professors and junior developers. One question box, one short
answer (2–4 sentences). Every fact links to its source: the exact moment in a YouTube
lecture, or the web page it came from.

```
"What is a deadlock?"
   │ 1. search YouTube for lecture-length videos (Data API or yt-dlp)
   ▼
captions with timestamps (youtube-transcript-api, cached)
   │ 45 s windows → Gemini embeddings → Pinecone "web" namespace (indexed once, reused)
   ▼
retrieve across the videos ──► strong match? ──► Gemini answers ONLY from the excerpts,
   │                                              each fact linked to the video moment
   │ no match, or YouTube unreachable
   ▼
2. Gemini with Google Search grounding ──► short answer + the web pages it used
   │ still nothing reliable
   ▼
"I couldn't find a reliable source that explains this."
```

The repo also keeps the original single-lecture pipeline (`src/ingest.py`, `src/rag.py`,
`src/summarize.py`, REST API in `api.py`). That pipeline transcribes with Whisper, answers
with `[mm:ss]` citations and produces chapter summaries, and the evaluation numbers below
come from it.

## Features
- **Lecture videos first:** answers come from what real lecturers say, and each fact links to the second in the video where it is said
- **Web fallback:** if no lecture covers the question, or YouTube blocks the server, the answer uses Google Search grounding and lists the pages used
- **No made-up answers:** weak matches are refused; citation tags the model invents are dropped
- **Fast repeat questions:** each video is embedded once and reused from Pinecone; captions are cached
- **One clean screen:** a question box and an answer block, with a per-visit question cap in demo mode
- **Single-lecture mode (code + API):** Whisper transcription, `[mm:ss]` doubt answering, chapter summaries, evaluation harness

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY and PINECONE_API_KEY (both have free tiers)
```
Whisper decodes audio with PyAV, so no separate ffmpeg install is needed for local files.

## Run
```bash
# 1. ingest a lecture (CLI) — or use the sidebar in the UI
python -m src.ingest "https://www.youtube.com/watch?v=XXXX" --video-id dbms_lec3

# 2. UI
streamlit run app.py

# 3. API (optional)
uvicorn api:app --reload      # docs at http://127.0.0.1:8000/docs
```

## Deploy a public demo (Streamlit Community Cloud, free)
1. Go to share.streamlit.io and choose **Create app**. Pick this repo, branch `main`, and the
   file `app.py`. Under **Advanced settings**, choose Python 3.11.
2. Add these secrets in TOML format. Streamlit passes them to the app as environment variables:
   ```toml
   GEMINI_API_KEY = "..."
   PINECONE_API_KEY = "..."
   DEMO_MODE = "true"          # visitors can only ask; ingesting is turned off
   DEMO_MAX_QUESTIONS = "15"   # per browser session, protects the free-tier quota
   YOUTUBE_API_KEY = "..."     # recommended on the cloud, see below
   ```
   YouTube often blocks yt-dlp searches and caption downloads from cloud servers. A free
   YouTube Data API key (Google Cloud Console → enable *YouTube Data API v3* → Credentials →
   API key) makes search reliable. If captions are still blocked on the host, "Ask anything"
   says so politely, and it works normally when you run the app locally.
3. Deploy. The lecture already in `data/transcripts/` is listed automatically. Its vectors are
   already in your Pinecone index, so visitors can start asking straight away.

## Evaluate
1. Ingest 3–5 lectures (e.g. NPTEL / MIT OCW).
2. Fill `eval/qa.jsonl` with ~50 questions: `gold_sec` = where the answer is explained; `null` for unanswerable
   questions (add ~10). Optionally time yourself scrubbing for the answer → `manual_find_sec`.
3. `python -m eval.run_eval --judge` → prints and saves `eval/results.json`.

Results on a 26-question benchmark (21 answerable + 5 off-topic) over a 22-minute lecture on the Model Context Protocol:

| Metric | Value |
|---|---|
| hit@5 (correct moment in top-5 retrieved chunks) | **95.2%** |
| MRR | **0.794** |
| Citation accuracy (cited timestamp near the true moment) | **100%** |
| Faithfulness (LLM judge: every claim supported by excerpts) | **95.2%** |
| Correct refusals on off-topic questions | **100%** |
| Median answer latency (Gemini free tier) | 15.6 s |

## Tests
```bash
pytest -q      # 31 tests; Gemini and Pinecone are mocked, so no keys are needed
```

## Project structure
```
src/config.py      env-driven settings
src/chunking.py    segment → overlapping time-window chunks
src/llm.py         Gemini generation + embeddings
src/store.py       Pinecone upsert/query
src/ingest.py      download → transcribe → chunk → embed → index (transcript cached)
src/rag.py         retrieve → grounded answer with citations / refusal
src/summarize.py   chapter summaries + overview
app.py             Streamlit UI
api.py             FastAPI endpoints
eval/run_eval.py   evaluation harness
```

## Design choices (interview notes)
- **Time-window chunks instead of token chunks**, so every vector maps to a playable time range; overlap keeps ideas that cross a boundary.
- **Namespace per lecture** keeps retrieval scoped to the video the student is watching.
- **Two hallucination guards:** a retrieval-score threshold before the LLM call, and a prompt that restricts the model to the excerpts and requires citations. Faithfulness is *measured*, not assumed.
- **Transcript caching:** Whisper is the slowest step, so re-indexing (new chunk size or embedding model) doesn't re-transcribe.
- **Clean re-indexing:** a lecture's namespace is cleared before upserting, so a new chunk size never leaves stale chunks in retrieval.
- **Demo mode:** the public link allows questions only, capped per session, so it cannot burn the API quota.
- **Input safety:** video ids are validated (they become file names and namespaces), and the API returns 400/404 instead of crashing.
