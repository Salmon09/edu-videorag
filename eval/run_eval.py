"""Evaluate retrieval + grounding on a hand-labelled question set.

eval/qa.jsonl, one JSON per line:
  {"video_id": "dbms_lec3", "question": "What is a foreign key?", "gold_sec": 754}
  {"video_id": "dbms_lec3", "question": "Who won the 2011 World Cup?", "gold_sec": null}   # unanswerable
gold_sec = second in the video where the answer is explained (find it by watching once).

Optional "manual_find_sec": how long it took YOU to find that moment by scrubbing the video
-> lets you report a real time-to-answer comparison.

Run:  python -m eval.run_eval [--judge]
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

from src import config, llm
from src.rag import ask

TOL = 30  # seconds of tolerance around gold_sec

JUDGE = """Given lecture EXCERPTS and an ANSWER, reply with only YES if every claim in the
answer is supported by the excerpts, otherwise only NO.

EXCERPTS:
{ctx}

ANSWER:
{ans}"""


PAUSE = 4  # seconds between questions: keeps us under Gemini free-tier rate limits


def with_retry(fn, *args, **kw):
    """Retry on rate-limit (429 / quota) errors with growing waits."""
    for wait in (20, 40, 60, None):
        try:
            return fn(*args, **kw)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if wait is None or not any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "quota", "503")):
                raise
            print(f"   rate-limited, waiting {wait}s and retrying...", flush=True)
            time.sleep(wait)


def covers(hit, t):
    return hit["start"] - TOL <= t <= hit["end"] + TOL


def main(judge: bool):
    rows = [json.loads(l) for l in Path(__file__).with_name("qa.jsonl").read_text().splitlines() if l.strip()]
    hit_k, rr, cite_ok, faithful, refuse_ok, lat, manual = [], [], [], [], [], [], []

    for i, r in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {r['question'][:60]}", flush=True)
        out = with_retry(ask, r["question"], r["video_id"])
        print(f"   -> {'REFUSED' if out['refused'] else 'answered'} ({out['latency_s']}s)", flush=True)
        time.sleep(PAUSE)
        lat.append(out["latency_s"])
        gold = r.get("gold_sec")

        if gold is None:  # unanswerable: should refuse
            refuse_ok.append(out["refused"])
            continue

        ranked = sorted(out["sources"], key=lambda h: -h["score"])
        ranks = [i + 1 for i, h in enumerate(ranked) if covers(h, gold)]
        hit_k.append(bool(ranks))
        rr.append(1 / ranks[0] if ranks else 0.0)
        cite_ok.append(any(abs(c - gold) <= TOL + config.CHUNK_SEC for c in out["citations"]))
        if r.get("manual_find_sec"):
            manual.append(r["manual_find_sec"])

        if judge and not out["refused"]:
            ctx = "\n\n".join(h["text"] for h in out["sources"])
            verdict = with_retry(llm.generate, JUDGE.format(ctx=ctx, ans=out["answer"]), temperature=0)
            faithful.append(verdict.upper().startswith("YES"))

    pct = lambda xs: f"{100 * sum(xs) / len(xs):.1f}%" if xs else "n/a"
    report = {
        "questions": len(rows),
        f"hit@{config.TOP_K}": pct(hit_k),
        "MRR": round(st.mean(rr), 3) if rr else "n/a",
        "citation_accuracy": pct(cite_ok),
        "faithfulness (LLM judge)": pct(faithful) if judge else "skipped (use --judge)",
        "correct_refusals_on_unanswerable": pct(refuse_ok),
        "median_latency_s": st.median(lat) if lat else "n/a",
    }
    if manual and lat:
        report["median_manual_find_s"] = st.median(manual)
        report["time_saved"] = f"{100 * (1 - st.median(lat) / st.median(manual)):.0f}%"

    print(json.dumps(report, indent=2))
    Path(__file__).with_name("results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    main(ap.parse_args().judge)
