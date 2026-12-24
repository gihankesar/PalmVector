"""PalmVector experiment 10: paired 31D/33D descriptive comparison. No training."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

UP = "recordings/angle_0_thumbs_up_right_20261224_223747_090704.npz"
DOWN = "recordings/angle_180_thumbs_down_right_20261224_223813_353812.npz"
AXES = ("thumb_screen_x", "thumb_screen_y")


def screen_direction(image, width, height, minimum):
    """Unmirrored image landmarks. Small projections have unstable directions."""
    a = np.asarray(image, dtype=float)
    if a.shape != (21, 3):
        return None
    delta = (a[4, :2] - a[2, :2]) * [width, height]
    length = np.linalg.norm(delta)
    if not np.isfinite(length) or length < minimum or length == 0:
        return None
    return delta / length


def measure(path, label, minimum):
    from scripts.replay_thresholds import load
    from palmvector.vision.detector import HandDetector
    from palmvector.geometry.anatomical import anatomical_vector
    frames, times, meta = load(path)
    counts, samples = Counter(), []
    with HandDetector() as detector:
        for frame, t in zip(frames, times, strict=True):
            hands, _ = detector.detect(frame, int(t))
            if not hands:
                counts["missing"] += 1
                continue
            h = hands[0]
            if h.handedness != "Right":
                counts["side"] += 1
                continue
            x = anatomical_vector(h.world, h.handedness)
            if x is None or x.shape != (31,) or not np.isfinite(x).all():
                counts["invalid31"] += 1
                continue
            counts["valid31"] += 1
            unit = screen_direction(h.image, frame.shape[1], frame.shape[0], minimum)
            if unit is None:
                counts["projection"] += 1
                continue
            samples.append(np.concatenate((x, unit)))
    print(f"{label}: {path.name} brightness={meta['mean_brightness']:.2f}")
    print(f"  frames={len(frames)} missing={counts['missing']} side_mismatch={counts['side']} "
          f"invalid31={counts['invalid31']} valid31={counts['valid31']} "
          f"projection_rejected={counts['projection']} usable33={len(samples)}")
    return np.asarray(samples).reshape(-1, 33)


def report(up, down, names, output):
    if min(len(up), len(down)) < 2:
        raise ValueError("Insufficient usable frames. Check detection, physical hand and projection.")
    rows = []
    for i, name in enumerate(names):
        a, b = up[:, i], down[:, i]
        lo, hi = np.percentile(a, [5, 95])
        low, high = np.percentile(b, [5, 95])
        rows.append(dict(feature=name, up_n=len(a), down_n=len(b),
                         up_mean=a.mean(), down_mean=b.mean(),
                         up_sd=a.std(), down_sd=b.std(),
                         up_p05=lo, up_p95=hi, down_p05=low, down_p95=high,
                         abs_mean_gap=abs(a.mean()-b.mean()),
                         disjoint_central_90=bool(hi < low or high < lo)))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("Original features with non-overlapping central 90% ranges:",
          sum(r["disjoint_central_90"] for r in rows[:31]), "/ 31")
    for r in rows[-2:]:
        print(f"{r['feature']}  mean [p05, p95]  "
              f"up={r['up_mean']:.3f} [{r['up_p05']:.3f}, {r['up_p95']:.3f}]  "
              f"down={r['down_mean']:.3f} [{r['down_p05']:.3f}, {r['down_p95']:.3f}]")
    print(f"Expected Y sign: up negative {np.mean(up[:, -1]<0):.1%}, "
          f"down positive {np.mean(down[:, -1]>0):.1%}")
    print("Descriptive only. Both feature sets use the same accepted frames.")
    print("Saved", output)


def main():
    from palmvector.geometry.anatomical import FEATURE_NAMES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--up", type=Path, default=Path(UP))
    parser.add_argument("--down", type=Path, default=Path(DOWN))
    parser.add_argument("--min-px", type=float, default=5.0)
    args = parser.parse_args()
    if not np.isfinite(args.min_px) or args.min_px < 0:
        parser.error("Use a finite nonnegative minimum projection length.")
    if args.up.resolve() == args.down.resolve():
        parser.error("Supply different recordings.")
    for path in (args.up, args.down):
        if not path.is_file():
            parser.error(f"Missing {path}. Run from PalmVector root.")
    print(f"Minimum projected MCP-to-tip distance: {args.min_px:g} px")
    up = measure(args.up, "Up", args.min_px)
    down = measure(args.down, "Down", args.min_px)
    report(up, down, (*FEATURE_NAMES, *AXES),
           Path("outputs") / f"thumbs_{args.up.stem}_{args.down.stem}_{args.min_px:g}px.csv")


if __name__ == "__main__":
    main()
