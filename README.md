# Edu-VideoRAG

A multimodal GenAI framework that turns recorded lectures into searchable, question-answerable material.
Ask a doubt and get an answer grounded **only** in the lecture, with clickable `[mm:ss]` citations.
You can also generate chapter-wise summaries.

```
Video / YouTube URL
   │  yt-dlp
   ▼
Audio ──► faster-whisper ──► timestamped segments ──► 60 s windows (10 s overlap)
                                                          │ Gemini embeddings
                                                          ▼
                                                     Pinecone (namespace per lecture)
Question ──► query embedding ──► top-k chunks ──► score < threshold? ──► refuse
                                                          │ else
                                                          ▼
                                     Gemini: answer only from excerpts + [mm:ss] citations
```

## Features
- **Doubt resolution (RAG):** retrieval over timestamped transcript chunks; the answer must cite timestamps; low-confidence retrieval → "not covered" instead of a guess
- **Chapter summaries:** map-reduce summarisation (~5-minute chapters + overview + takeaways)
- **Jump to the moment:** for YouTube sources the UI seeks the video to the cited timestamp
- **Evaluation harness:** hit@k, MRR, citation accuracy, LLM-judge faithfulness, refusal rate on unanswerable questions, latency vs. manual search
- **REST API** (FastAPI) for other clients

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
pytest -q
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
