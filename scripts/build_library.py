"""Build (or top up) the SPPU lecture library. Run on your laptop, not on the server.

    python scripts/build_library.py                      # all 4 subjects
    python scripts/build_library.py --subject PCC203COM  # one subject (Operating Systems)
    python scripts/build_library.py --per-topic 1        # faster first pass
    python scripts/build_library.py --keep-going         # unattended: waits out YouTube limits
    python scripts/build_library.py --whisper            # make our own transcripts when captions are refused

Re-running continues where it stopped; topics already filled are skipped.
"""
import argparse
import os
import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.library import build, iter_topics, load_manifest, subjects  # noqa: E402


def remaining(codes, per_topic):
    m = load_manifest()["topics"]
    return sum(1 for t in iter_topics(codes)
               if len(m.get(f"{t.subject_code}|{t.unit}|{t.topic}", [])) < (per_topic or 2))


def main():
    codes = [s["code"] for s in subjects()]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subject", action="append", choices=codes, help="subject code; repeatable")
    p.add_argument("--per-topic", type=int, default=None, help="videos per topic (default 2)")
    p.add_argument("--keep-going", action="store_true",
                   help="when YouTube rate-limits, wait and continue automatically until done")
    p.add_argument("--whisper", action="store_true",
                   help="when YouTube refuses captions, download the audio and transcribe it locally (slower, never rate-limited on captions)")
    p.add_argument("--wait-min", type=int, default=45, help="minutes to wait between attempts (default 45)")
    p.add_argument("--max-rounds", type=int, default=20, help="give up after this many attempts")
    a = p.parse_args()
    if a.whisper:
        from src import config
        config.WHISPER_FALLBACK = True
        print(f"Whisper fallback ON (model: {config.WHISPER_MODEL}, beam: {config.WHISPER_BEAM}). "
              "Videos without usable captions are transcribed on this laptop.")

    rounds = 0
    while True:
        rounds += 1
        stats = build(a.subject, a.per_topic)
        left = remaining(a.subject, a.per_topic)
        print(f"\nRound {rounds}: {stats['videos_added']} new videos, {stats['chunks']} chunks. "
              f"Topics still to fill: {left}.")
        if not stats["stopped_early"] or not a.keep_going or left == 0 or rounds >= a.max_rounds:
            break
        resume = datetime.now() + timedelta(minutes=a.wait_min)
        who = "Gemini's free embedding quota is used up" if stats.get("quota") else "YouTube is rate-limiting"
        print(f"{who}. Waiting {a.wait_min} min, resuming at {resume:%H:%M}. "
              "Leave this window open (Ctrl+C to stop; progress is saved).")
        time.sleep(a.wait_min * 60)

    if stats["stopped_early"]:
        print("Stopped early to avoid YouTube rate limits. Re-run the same command later to continue.")
    elif stats["missing"]:
        print(f"{len(stats['missing'])} topics found no captioned video:")
        for k in stats["missing"]:
            print("  -", k.replace("|", " · "))
    else:
        print("Library complete.")


if __name__ == "__main__":
    main()
