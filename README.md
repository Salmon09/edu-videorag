# Edu-VideoRAG: Retrieval-Augmented Generation over lecture videos (SPPU)

**Ask an SPPU Computer Engineering / CSE syllabus doubt and get a short answer from real lecture videos,
with a link to the exact second where it is explained.**

Built for SPPU students (2024 pattern) and freshers preparing for interviews. Pick a subject,
type the question the way it appears in a question paper, and get 2–4 sentences. Each fact
links to the lecture moment it came from, and the answer names the syllabus unit. Questions
outside the syllabus are politely refused instead of guessed.

| Subject | Semester | Computer Engg code | CSE code | Units |
|---|---|---|---|---|
| Data Structures | SE Sem III | PCC201COM | same course | 5 |
| Operating Systems | SE Sem III | PCC203COM | PCC203CSE | 5 |
| Database Management Systems | SE Sem IV | PCC251COM | PCC251CSE | 5 |
| Computer Networks | TE Sem V | PCC302COM | PCC301CSE (closely matching) | 5 |

149 syllabus topics in total, listed in `syllabus/sppu_2024_comp.json`.

**Who it covers:** SPPU **Computer Engineering** and **Computer Science & Engineering (CSE)**
students, for these four subjects. Other branches and subjects can be added by extending the
syllabus file and running the library builder.

## Core AI concepts in this project

| Concept | Share | Where it lives |
|---|---|---|
| **RAG** (headline) | 50% | 149-topic lecture library in Pinecone, Gemini embeddings, subject/unit metadata filters, relevance threshold, answers cite `[S#]` passages that link to the exact second (`src/library.py`, `src/syllabus_qa.py`) |
| **LLM / Generative AI** | 25% | Gemini writes 2–4 sentence grounded answers; invented citations are dropped and uncited answers refused |
| **Agentic AI** | 15% | Study agent with Gemini function calling: decides to search, rephrase, check the syllabus or suggest outside videos; max 4 tool rounds; every step shown (`src/agent.py`) |
| **Transformer** | 10% | Whisper (encoder-decoder transformer, faster-whisper) transcribes lectures when captions are blocked |

```mermaid
pie title Core AI concepts
  "RAG" : 50
  "LLM / GenAI" : 25
  "Agentic AI" : 15
  "Transformer (Whisper)" : 10
```

## How it works
```
OFFLINE, on a laptop (YouTube blocks most cloud servers)
syllabus topic ──► YouTube search (trusted channels first: NPTEL, Neso Academy, Jenny's Lectures, Abdul Bari…)
   ──► captions with timestamps ──► 45 s chunks ──► Gemini embeddings
   ──► Pinecone "sppu" namespace, every chunk tagged with subject · unit · topic

ONLINE (Streamlit app; only the optional suggest_web_videos tool touches YouTube, for titles and links)
Study agent (default): Gemini plans with tools ──► search_lectures · list_syllabus_units · suggest_web_videos
   ──► reads results, rephrases if the match is weak ──► final answer citing [S#]
Direct mode (agent off, or fallback if the agent fails):
question + subject ──► search only that subject's chunks ──► relevance < threshold? ──► "not in the syllabus"
   │ else
   ▼
Gemini: 2–4 sentences ONLY from the excerpts, every fact cites a lecture moment
   ▼
answer + unit name + links that open each video at the right second
```

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                               # then add GEMINI_API_KEY and PINECONE_API_KEY
```

## 1. Build the lecture library (once, on your laptop)
```bash
python scripts/build_library.py --subject PCC203COM --per-topic 1   # try one subject first
python scripts/build_library.py                                     # all 4 subjects, 2 videos per topic
python scripts/build_library.py --per-topic 1 --whisper --keep-going # unattended, never blocked on captions
```
**Ingestion pipeline.** For each topic the builder searches YouTube, ranks trusted channels
first, and gets a timestamped transcript by the first route that works: YouTube captions,
yt-dlp's caption track, or (with `--whisper`) the lecture audio transcribed locally with
faster-whisper. After YouTube answers 429, caption routes are skipped for 30 minutes and
Whisper takes over, so rate limits slow the build instead of stopping it.

It is safe to stop and re-run: finished topics are skipped. `data/library/manifest.json`
records which videos were chosen for each topic. Commit it so the library is reproducible.

## 2. Run the app
```bash
streamlit run app.py
```

## 3. Evaluate
```bash
python eval/run_sppu_eval.py
```
It uses 24 syllabus-style questions spread across all four subjects, plus 4 off-topic
questions, and reports:
- unit hit@5: a retrieved chunk comes from the expected syllabus unit
- answer rate: in-syllabus questions that got a cited answer
- refusal rate: off-topic questions correctly refused
- median latency

Results are saved to `eval/sppu_results.json`.

## Deploy (Streamlit Community Cloud, free)
Deploy `app.py` from this repo. In **Secrets**, set:
```toml
GEMINI_API_KEY = "..."
PINECONE_API_KEY = "..."
DEMO_MODE = "true"          # caps questions per visit to protect the free tier
```
The server only reads the Pinecone library, so YouTube blocking cloud IPs doesn't matter.

## Tests
```bash
pytest -q      # 54 tests; YouTube, Gemini and Pinecone are mocked, so no keys are needed
```

## Project structure
```
syllabus/sppu_2024_comp.json   subjects → units → topics (SPPU 2024 pattern)
scripts/build_library.py       builds the lecture library (laptop)
src/library.py                 topic → videos → captions → tagged chunks; resumable manifest
src/web_search.py              YouTube search (Data API or yt-dlp) + caption fetching/caching
src/syllabus_qa.py             subject-filtered retrieval → grounded, cited short answer / refusal
src/agent.py                   study agent: Gemini function-calling loop over 3 tools, step trace
src/llm.py, src/store.py       Gemini + Pinecone wrappers
app.py                         Streamlit UI (subject, question, agent toggle, answer, agent steps)
eval/run_sppu_eval.py          SPPU evaluation
src/ingest.py, src/rag.py,     original single-lecture pipeline (Whisper, [mm:ss] answers,
src/summarize.py, api.py       chapter summaries, REST API) with its own eval below
```

## Design choices (interview notes)
- **Offline library, online lookup:** the slow and fragile work (YouTube search, captions, embeddings) happens once on a laptop. The live app only does a vector search and one LLM call, so it is fast and works on cloud hosts that YouTube blocks.
- **Metadata-tagged chunks** (subject, unit, topic) allow subject filtering and let the answer name the syllabus unit.
- **Trusted channels first:** the builder ranks known teaching channels above random uploads, which keeps answer quality consistent.
- **Two hallucination guards:** a relevance threshold before the LLM call, and a prompt that restricts the model to the excerpts and requires citations. Invented citation tags are dropped, and an answer with no valid citation is refused.
- **Resumable builds:** the manifest is saved after every topic, so free-tier rate limits or a closed laptop lose no work. Embedding calls retry on 429.
- **Agent with guard rails:** the study agent may only answer from passages its own tools returned; tags are global across tool calls, so citations stay valid when it searches twice. Tool rounds are capped, a failing tool becomes a readable error for the model, and the app falls back to direct search if the agent fails.
- **Time-window chunks** map every vector to a playable moment, so each citation opens the video at the right second.

## Original single-lecture evaluation
The earlier pipeline (one ingested lecture, Whisper transcription) was benchmarked on 26
questions over a 22-minute lecture:

| Metric | Value |
|---|---|
| hit@5 (correct moment in top-5 retrieved chunks) | **95.2%** |
| MRR | **0.794** |
| Citation accuracy (cited timestamp near the true moment) | **100%** |
| Faithfulness (LLM judge: every claim supported by excerpts) | **95.2%** |
| Correct refusals on off-topic questions | **100%** |
| Median answer latency (Gemini free tier) | 15.6 s |

