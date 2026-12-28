"""Summarize the two physical sideways holds in a Day 8 guided CSV."""
import argparse
import csv
from collections import Counter


def summarize(rows):
    counts = Counter()
    for r in rows:
        if r["cue"] != "SIDEWAYS":
            continue
        reason = r["reason"]
        if reason == "sideways":
            outcome = "correct rejection"
        elif reason != "ok":
            outcome = reason
        elif r["shape"] != "Extended Thumb":
            outcome = "other shape"
        else:
            outcome = "vertical decision"
        counts[r["requested_hand"], outcome, r["shape"], r["prediction"]] += 1
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log")
    args = p.parse_args()
    with open(args.log, newline="", encoding="utf-8-sig") as f:
        counts = summarize(csv.DictReader(f))
    if not counts:
        p.error("No SIDEWAYS rows found. Select a guided log.")
    for (hand, outcome, shape, code), n in sorted(counts.items()):
        print(f"{hand:5} {n:3} frames | {outcome} | {shape} -> {code}")
