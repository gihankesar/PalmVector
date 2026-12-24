"""Compare two stationary recordings of the same gesture, one per hand."""
import argparse
import csv
from pathlib import Path
import numpy as np
from palmvector.geometry.anatomical import anatomical_vector, FEATURE_NAMES, SCHEMA


def collect(path, side):
    from scripts.replay_thresholds import load
    from palmvector.vision.detector import HandDetector
    frames, times, meta = load(path)
    rows = []
    missing = mismatch = invalid = 0
    with HandDetector() as detector:
        for frame, tick in zip(frames, times, strict=True):
            hands, _ = detector.detect(frame, int(tick))
            if not hands:
                missing += 1
                continue
            if hands[0].handedness != side:
                mismatch += 1
                continue
            vector = anatomical_vector(hands[0].world, side)
            if vector is None or not np.isfinite(vector).all():
                invalid += 1
                continue
            rows.append(vector)
    print(f"{side}: usable={len(rows)}/{len(frames)}, missing={missing}, "
          f"side_mismatch={mismatch}, invalid={invalid}, brightness={meta['mean_brightness']:.2f}")
    if len(rows) < 2:
        raise ValueError(f"Too few usable {side} frames. Check clip labels and camera convention.")
    return np.stack(rows)


def direction_gap(right, left):
    def unit_means(x):
        m = x[:, :12].reshape(-1, 4, 3).mean(axis=0)
        lengths = np.linalg.norm(m, axis=1, keepdims=True)
        if np.any(lengths < 1e-8):
            raise ValueError("Mean direction undefined. Use a stationary pose.")
        return m / lengths
    r, l = unit_means(right), unit_means(left)
    def gap(v):
        return np.degrees(np.arccos(np.clip((r * v).sum(axis=1), -1, 1)))
    # Undo only the left Z reflection for the uncorrected comparison.
    return gap(l * [1, 1, -1]), gap(l)


def report(right, left, path):
    before, after = direction_gap(right, left)
    print("Angle between mean proximal directions (degrees)")
    for finger, a, b in zip(("index", "middle", "ring", "little"), before, after):
        print(f"{finger:7} before={a:.3f} after={b:.3f}")
    print(f"Mean gap: {before.mean():.3f} -> {after.mean():.3f} degrees")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["schema","feature","right_mean","left_mean","right_sd","left_sd",
                         "abs_gap_before","abs_gap_after"])
        for i, name in enumerate(FEATURE_NAMES):
            r, l = right[:, i], left[:, i]
            a, b = r.mean(), l.mean()
            raw = -b if i in (2, 5, 8, 11) else b
            writer.writerow([SCHEMA, name, a, b, r.std(), l.std(), abs(a-raw), abs(a-b)])
    print("Saved", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("right", type=Path)
    parser.add_argument("left", type=Path)
    args = parser.parse_args()
    if args.left.resolve() == args.right.resolve():
        parser.error("Supply distinct right and left clips.")
    out = Path("outputs") / f"cross_hand_{args.right.stem}_{args.left.stem}.csv"
    report(collect(args.right, "Right"), collect(args.left, "Left"), out)


if __name__ == "__main__":
    main()
