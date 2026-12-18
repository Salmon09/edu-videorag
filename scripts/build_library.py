"""Build (or top up) the SPPU lecture library. Run on your laptop, not on the server.

    python scripts/build_library.py                      # all 4 subjects
    python scripts/build_library.py --subject PCC203COM  # one subject (Operating Systems)
    python scripts/build_library.py --per-topic 1        # faster first pass

Re-running continues where it stopped; topics already filled are skipped.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.library import build, subjects  # noqa: E402


def main():
    codes = [s["code"] for s in subjects()]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subject", action="append", choices=codes, help="subject code; repeatable")
    p.add_argument("--per-topic", type=int, default=None, help="videos per topic (default 2)")
    a = p.parse_args()
    stats = build(a.subject, a.per_topic)
    print(f"\nDone: {stats['videos_added']} new videos, {stats['chunks']} chunks, "
          f"{stats['skipped']} topics already complete.")
    if stats["stopped_early"]:
        print("Stopped early to avoid YouTube rate limits. Re-run the same command later to continue.")
    elif stats["missing"]:
        print(f"{len(stats['missing'])} topics found no captioned video:")
        for k in stats["missing"]:
            print("  -", k.replace("|", " · "))


if __name__ == "__main__":
    main()
