"""Replay stationary hand clips using PalmVector's production detector."""
import argparse
import csv
from pathlib import Path

import numpy as np

from palmvector.geometry.configuration import FINGERS, extract_configuration
from scripts.replay_thresholds import load


def evaluate(path, expected, detector):
    frames, times, meta = load(path)
    rows = []
    for frame, t in zip(frames, times, strict=True):
        hands, _ = detector.detect(frame, int(t))
        hand = hands[0] if hands else None
        side = hand.handedness if hand else ""
        config = extract_configuration(hand.world, side) if hand else None
        row = dict(clip=path.name, angle=meta["angle"], timestamp_ms=int(t),
                   detected=int(bool(hands)), side=side, expected=expected,
                   valid=int(config is not None))
        for metric in ("elevation", "lateral", "compactness"):
            values = getattr(config, metric) if config else [None]*4
            row.update({name+"_"+metric: val for name, val in zip(FINGERS, values)})
        rows.append(row)
    return rows


def main():
    from palmvector.vision.detector import HandDetector
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", choices=["Left", "Right"], required=True)
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    for clip in args.clips:
        with HandDetector() as detector:
            rows = evaluate(clip, args.hand, detector)
        out = Path("outputs") / (clip.stem + "_configuration.csv")
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        good = [r for r in rows if r["valid"] and r["side"] == args.hand]
        print(out, "frames", len(rows), "detected", sum(r["detected"] for r in rows),
              "side mismatches", sum(r["detected"] and r["side"] != args.hand for r in rows),
              "usable", len(good))
        for finger in FINGERS:
            for metric in ("elevation", "lateral", "compactness"):
                key = finger + "_" + metric
                vals = [r[key] for r in good if r[key] is not None]
                if len(vals) < 2:
                    print(key, "insufficient data", len(vals))
                    continue
                # Circular SD for a heading that wraps at +/-180 degrees.
                if metric == "lateral":
                    resultant = abs(np.mean(np.exp(1j*np.radians(vals))))
                    sd = np.degrees(np.sqrt(-2*np.log(np.clip(resultant, 1e-15, 1))))
                else:
                    sd = np.std(vals)
                print(f"{key}: n={len(vals)}, SD={sd:.4f}")


if __name__ == "__main__":
    main()
