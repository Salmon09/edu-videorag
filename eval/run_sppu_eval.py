"""Evaluate the SPPU library on syllabus-style questions (run after building the library).

    python eval/run_sppu_eval.py

Metrics
- unit hit@k   : a top-k retrieved chunk comes from the expected syllabus unit
- answer rate  : in-syllabus questions that got a cited answer
- refusal rate : out-of-syllabus questions (unit = null) correctly refused
- latency      : median seconds per question
"""
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config, llm, store  # noqa: E402
from src.syllabus_qa import answer  # noqa: E402

HERE = Path(__file__).parent


def main():
    rows = [json.loads(l) for l in (HERE / "sppu_questions.jsonl").read_text().splitlines() if l.strip()]
    inside = [r for r in rows if r["unit"]]
    outside = [r for r in rows if not r["unit"]]
    hits, answered, refused, lat = 0, 0, 0, []
    for r in rows:
        if r["unit"]:
            qvec = llm.embed([r["question"]], task="RETRIEVAL_QUERY")[0]
            top = store.query_filtered(qvec, config.TOP_K, store.SYLLABUS_NAMESPACE, {"subject": r["subject"]})
            hit = any(h.get("unit") == r["unit"] for h in top)
            hits += hit
        res = answer(r["question"], r["subject"])
        lat.append(res["latency_s"])
        if r["unit"]:
            answered += not res["refused"]
        else:
            refused += res["refused"]
        print(f"{'✓' if (r['unit'] and not res['refused']) or (not r['unit'] and res['refused']) else '✗'} "
              f"{r['subject']} U{r['unit'] or '-'}  {r['question'][:60]}")
    results = {
        "questions": len(rows),
        f"unit_hit@{config.TOP_K}": round(hits / len(inside), 3),
        "answer_rate": round(answered / len(inside), 3),
        "refusal_rate_out_of_syllabus": round(refused / len(outside), 3),
        "median_latency_s": round(statistics.median(lat), 2),
    }
    print(json.dumps(results, indent=2))
    (HERE / "sppu_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
