"""Study agent: Gemini decides which tools to use to answer an SPPU doubt (agentic RAG).

    question ──► Gemini (function calling) ──► search_lectures      (RAG over the lecture library)
                     ▲        │               ├─► list_syllabus_units (find the right unit / rephrase)
                     │        │               └─► suggest_web_videos  (when the library lacks it)
                     └─ tool results ◄────────┘
    ...repeats up to MAX_STEPS, then a final answer that cites lecture excerpts [S#].

Every lecture passage the agent sees gets a global tag [S1], [S2], ... so the final answer is
linked to the exact second in the lecture with the same citation code as the plain RAG path.
"""
from __future__ import annotations

import time

from . import config, library, llm, store, web_search
from .chunking import fmt_ts
from .syllabus_qa import NOT_COVERED, link_citations

MAX_STEPS = 4            # tool rounds before the agent must answer
MAX_CALLS_PER_STEP = 3
PASSAGE_CHARS = 700

SYSTEM = f"""You are a study assistant for SPPU Computer Engineering students (2024 pattern).
You answer doubts using tools. Plan, then act:
1. Call search_lectures with a focused query (exam terms, not chatty words). If results are weak
   or off-topic, try ONE better query, or call list_syllabus_units to find the right unit name
   and search again with it.
2. Answer in 2 to 4 short sentences using ONLY lecture passages. After each fact cite its tag,
   e.g. [S3]. Never cite a tag you were not given.
3. If the lectures do not cover it, call suggest_web_videos and reply exactly
   "{NOT_COVERED}" followed by one line naming the suggested videos.
Never answer from your own memory."""

TOOLS = [
    {"name": "search_lectures",
     "description": "Semantic search over the indexed SPPU lecture videos. Returns tagged passages "
                    "[S#] with lecture title, channel, timestamp and a relevance score (0-1).",
     "parameters": {"type": "OBJECT", "properties": {
         "query": {"type": "STRING", "description": "Focused search query"},
         "subject": {"type": "STRING", "description": "Optional subject code, e.g. PCC203COM"}},
         "required": ["query"]}},
    {"name": "list_syllabus_units",
     "description": "List the units and topics of the SPPU syllabus, to find where a question belongs.",
     "parameters": {"type": "OBJECT", "properties": {
         "subject": {"type": "STRING", "description": "Optional subject code; all subjects if empty"}}}},
    {"name": "suggest_web_videos",
     "description": "Find YouTube lecture videos for a topic the library does not cover "
                    "(titles and links only; nothing is indexed).",
     "parameters": {"type": "OBJECT", "properties": {
         "query": {"type": "STRING", "description": "Topic to search"}},
         "required": ["query"]}},
]


class Session:
    """Holds every passage the agent has seen, so tags stay unique across tool calls."""

    def __init__(self, subject: str | None):
        self.subject = subject
        self.hits: list[dict] = []
        self.web: list[dict] = []

    # ── tools ─────────────────────────────────────────────────
    def search_lectures(self, query: str, subject: str | None = None) -> dict:
        subject = subject or self.subject
        vec = llm.embed([query], task="RETRIEVAL_QUERY")[0]
        found = store.query_filtered(vec, config.TOP_K, store.SYLLABUS_NAMESPACE,
                                     {"subject": subject} if subject else None)
        seen = {h["id"] for h in self.hits}
        passages = []
        for h in found:
            if h["id"] in seen:          # same passage again -> reuse its tag
                tag = next(i for i, x in enumerate(self.hits, 1) if x["id"] == h["id"])
            else:
                self.hits.append(h)
                tag = len(self.hits)
            passages.append({"tag": f"S{tag}", "score": round(float(h["score"]), 3),
                             "lecture": f"{h['title']} — {h['channel']} ({fmt_ts(h['start'])})",
                             "unit": f"{h.get('subject', '')} Unit {h.get('unit', '')}",
                             "text": h["text"][:PASSAGE_CHARS]})
        weak = not passages or max(p["score"] for p in passages) < config.MIN_SCORE
        return {"passages": passages, "weak_match": weak}

    def list_syllabus_units(self, subject: str | None = None) -> dict:
        subject = subject or self.subject
        out = []
        for s in library.subjects():
            if subject and s["code"] != subject:
                continue
            out.append({"code": s["code"], "name": s["name"],
                        "units": [{"unit": u["unit"], "title": u["title"], "topics": u["topics"][:8]}
                                  for u in s["units"]]})
        return {"subjects": out}

    def suggest_web_videos(self, query: str) -> dict:
        vids = web_search.search_videos(f"{query} SPPU lecture", n=3)
        self.web = [{"title": v.title, "channel": v.channel, "url": v.url} for v in vids]
        return {"videos": self.web}

    def run(self, name: str, args: dict) -> dict:
        fn = {"search_lectures": self.search_lectures,
              "list_syllabus_units": self.list_syllabus_units,
              "suggest_web_videos": self.suggest_web_videos}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**{k: v for k, v in args.items() if v not in (None, "")})
        except Exception as e:  # noqa: BLE001  a failing tool becomes a result the model can read
            return {"error": str(e)[:300]}


def summarise(name: str, args: dict, result: dict) -> str:
    """One readable line per tool call, shown to the student as the agent's 'thinking'."""
    if "error" in result:
        return f"{name} failed: {result['error'][:80]}"
    if name == "search_lectures":
        p = result.get("passages", [])
        best = max((x["score"] for x in p), default=0)
        return f"Searched lectures for “{args.get('query', '')}”: {len(p)} passages, best match {best:.2f}"
    if name == "list_syllabus_units":
        n = sum(len(s["units"]) for s in result.get("subjects", []))
        return f"Checked the syllabus: {n} units"
    if name == "suggest_web_videos":
        return f"Looked for outside videos: {len(result.get('videos', []))} found"
    return name


def answer(question: str, subject_code: str | None = None) -> dict:
    """Same output shape as syllabus_qa.answer(), plus `trace` and `steps`."""
    t0 = time.perf_counter()
    s = Session(subject_code)
    hint = f" (subject: {subject_code})" if subject_code else ""
    contents = [llm.user_turn(f"Student question{hint}: {question}")]
    trace, text, steps = [], "", 0

    for steps in range(1, MAX_STEPS + 2):
        final_round = steps > MAX_STEPS
        content, calls, text = llm.agent_step(contents, SYSTEM, TOOLS, allow_tools=not final_round)
        if not calls:
            break
        contents.append(content)
        results = []
        for name, args in calls[:MAX_CALLS_PER_STEP]:
            t = time.perf_counter()
            res = s.run(name, args)
            trace.append({"step": steps, "tool": name, "args": args,
                          "summary": summarise(name, args, res),
                          "ms": int((time.perf_counter() - t) * 1000)})
            results.append((name, res))
        contents.append(llm.tool_results_turn(results))

    out = {"question": question, "subject": subject_code, "answer": NOT_COVERED, "sources": [],
           "unit": None, "refused": True, "trace": trace, "steps": steps,
           "web_videos": s.web, "mode": "agent"}
    if text and NOT_COVERED not in text:
        linked, sources, order = link_citations(text, s.hits)
        if sources:      # an answer with no valid citation is not trusted
            top = s.hits[order[0] - 1]
            out.update(answer=linked, sources=sources, refused=False,
                       unit={"subject": top.get("subject"), "unit": top.get("unit"),
                             "unit_title": top.get("unit_title"), "topic": top.get("topic")})
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    return out
