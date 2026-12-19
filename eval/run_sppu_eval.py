"""Evaluate the SPPU library on syllabus-style questions (run after building the library).

    python eval/run_sppu_eval.py            # direct RAG
    python eval/run_sppu_eval.py --agent    # study agent (Gemini function calling)

Metrics
- unit hit@k   : a top-k retrieved chunk comes from the expected syllabus unit
- answer rate  : in-syllabus questions that got a cited answer
- refusal rate : out-of-syllabus questions (unit = null) correctly refused
- unit correct : answered questions whose cited lecture is from the expected unit
- latency      : median seconds per question (agent: also average tool calls)
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import agent, config, llm, store  # noqa: E402
from src.syllabus_qa import answer  # noqa: E402

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", action="store_true", help="answer with the study agent")
    use_agent = ap.parse_args().agent
    ask = agent.answer if use_agent else answer
    rows = [json.loads(l) for l in (HERE / "sppu_questions.jsonl").read_text().splitlines() if l.strip()]
    inside = [r for r in rows if r["unit"]]
    outside = [r for r in rows if not r["unit"]]
    hits, answered, refused, unit_ok, lat, tools = 0, 0, 0, 0, [], []
    for r in rows:
        if r["unit"]:
            qvec = llm.embed([r["question"]], task="RETRIEVAL_QUERY")[0]
            top = store.query_filtered(qvec, config.TOP_K, store.SYLLABUS_NAMESPACE, {"subject": r["subject"]})
            hit = any(h.get("unit") == r["unit"] for h in top)
            hits += hit
        res = ask(r["question"], r["subject"])
        lat.append(res["latency_s"])
        tools.append(len(res.get("trace", [])))
        if r["unit"]:
            answered += not res["refused"]
            unit_ok += bool(res["unit"]) and res["unit"].get("unit") == r["unit"]
        else:
            refused += res["refused"]
        print(f"{'✓' if (r['unit'] and not res['refused']) or (not r['unit'] and res['refused']) else '✗'} "
              f"{r['subject']} U{r['unit'] or '-'}  {r['question'][:60]}")
    results = {
        "mode": "agent" if use_agent else "direct",
        "questions": len(rows),
        f"unit_hit@{config.TOP_K}": round(hits / len(inside), 3),
        "answer_rate": round(answered / len(inside), 3),
        "refusal_rate_out_of_syllabus": round(refused / len(outside), 3),
        "unit_correct_of_answered": round(unit_ok / max(answered, 1), 3),
        "median_latency_s": round(statistics.median(lat), 2),
    }
    if use_agent:
        results["avg_tool_calls"] = round(sum(tools) / len(tools), 2)
    print(json.dumps(results, indent=2))
    (HERE / f"sppu_results{'_agent' if use_agent else ''}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
