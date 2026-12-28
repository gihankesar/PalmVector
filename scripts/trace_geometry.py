"""Repeat the Day 8 guided check and diagnose failed frames after capture."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from scripts import live_hybrid as live
from palmvector.geometry.anatomical import anatomical_vector
from palmvector.geometry.local_geometry import extract_local


def diagnose(points, side):
    """Find the first geometry function returning None on replay."""
    failures = []
    def trace(frame, event, value):
        if not frame.f_globals.get("__name__", "").startswith("palmvector.geometry."):
            return None
        if event == "return" and value is None and frame.f_code.co_name in (
            "extract_local", "extract_configuration", "extract", "calculate_angle",
            "angle", "anatomical_vector"):
            failures.append(f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno} "
                            f"{frame.f_code.co_name}")
        return trace
    old = sys.gettrace()
    try:
        sys.settrace(trace)
        result = anatomical_vector(points, side)
    finally:
        sys.settrace(old)
    if result is not None and result.shape == (31,) and np.isfinite(result).all():
        return "valid on replay"
    reason = failures[0] if failures else "invalid output"
    local = extract_local(points)
    if local is None:
        if points.shape != (21,3) or not np.isfinite(points).all():
            return reason + " | malformed landmarks"
        width = np.linalg.norm(points[17]-points[5])
        length = np.linalg.norm(points[9]-points[0])
        if min(width,length) <= 1e-9:
            return reason + " | collapsed palm axis"
        if width < .15*length:
            return reason + " | narrow palm"
        return reason + " | check palm axis alignment"
    p = local.coordinates
    short = [f"{i}-{i+1}" for base in (1,5,9,13,17) for i in range(base,base+3)
             if np.linalg.norm(p[i+1]-p[i]) < .015]
    return reason + (" | short segments " + ",".join(short) if short else "")


def main():
    original = live.measure
    captured = {}
    def observe(hands, side, width, height, tick):
        row = original(hands, side, width, height, tick)
        if row["status"] == "invalid_geometry":
            captured[tick] = (np.array(hands[0].world, dtype=float, copy=True), side)
        return row

    folder = Path("outputs/live")
    before = set(folder.glob("*.csv"))
    live.measure = observe
    try:
        live.main(True)
    finally:
        live.measure = original
    files = set(folder.glob("*.csv")) - before
    if len(files) != 1:
        raise RuntimeError("Expected a single new guided log. Run one preview at a time.")
    import csv
    counts = Counter()
    with files.pop().open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["reason"] == "invalid_geometry":
                key = int(row["timestamp_ms"])
                reason = diagnose(*captured[key]) if key in captured else "frame unavailable"
                counts[row["requested_hand"],row["cue"],reason] += 1
    print("Geometry failures during sampled holds:", sum(counts.values()))
    for (side,cue,reason), n in counts.most_common():
        print(f"{side} {cue} | {n} frames | {reason}")


if __name__ == "__main__":
    main()
