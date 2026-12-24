"""Day 4: compare paired 180-degree re-detections with an exact geometry control."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from palmvector.geometry.anatomical import anatomical_vector, FEATURE_NAMES
from scripts.compare_thumbs import screen_direction, UP


def replay(frames, times, rotate, detector_cls):
    counts = Counter()
    good = {}
    with detector_cls() as detector:
        for i, (image, t) in enumerate(zip(frames, times, strict=True)):
            if rotate:
                image = np.ascontiguousarray(image[::-1, ::-1])
            hands, _ = detector.detect(image, int(t))
            if not hands:
                counts["missing"] += 1
                continue
            h = hands[0]
            if h.handedness != "Right":
                counts["side_mismatch"] += 1
                continue
            v = anatomical_vector(h.world, "Right")
            if v is None:
                counts["invalid_geometry"] += 1
                continue
            d = screen_direction(h.image, image.shape[1], image.shape[0], 5.0)
            if d is None:
                counts["short_or_invalid_projection"] += 1
                continue
            good[i] = (v, d, np.asarray(h.world))
    return good, counts


def compare(a, b, times, out):
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return ["No usable frame pairs. Inspect detection and handedness before drawing conclusions."]
    va, da, world = map(np.stack, zip(*(a[i] for i in keys)))
    vb, db, _ = map(np.stack, zip(*(b[i] for i in keys)))
    control = [anatomical_vector(p * [-1., -1., 1.], "Right") for p in world]
    if any(x is None for x in control):
        raise ValueError("A valid original failed the exact landmark rotation control.")
    errors = np.abs(va - np.stack(control))
    diff = np.abs(va - vb)
    with (out / "features.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature","control_max_abs_error","redetected_mean_abs_change","redetected_p95_abs_change"])
        for j, name in enumerate(FEATURE_NAMES):
            writer.writerow([name, errors[:,j].max(), diff[:,j].mean(), np.percentile(diff[:,j],95)])
    with (out / "paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame","timestamp_ms","up_x","up_y","rotated_x","rotated_y"])
        writer.writerows((i,int(times[i]),*x,*y) for i,x,y in zip(keys, da, db))
    expected = (da[:,1] < 0) & (db[:,1] > 0)
    lines = [f"Expected up-to-down Y signs in {expected.sum()}/{len(keys)} pairs ({expected.mean():.1%}).",
             f"Mean screen Y changed from {da[:,1].mean():.4f} to {db[:,1].mean():.4f}.",
             f"Mean direction reversal error ||original + rotated|| = {np.linalg.norm(da+db,axis=1).mean():.5f} (ideal 0).",
             f"Exact landmark rotation control across all 31 features within absolute tolerance 1e-5: {bool(np.all(errors <= 1e-5))}."]
    for name, sl in [("Finger direction components",slice(0,12)),("Compactness",slice(12,16)),
                     ("Joint and thumb angles (degrees)",slice(16,28)),("Distances (palm widths)",slice(28,31))]:
        lines.append(f"{name}, mean absolute change after re-detection: {diff[:,sl].mean():.5f}.")
    return lines


def main():
    from scripts.replay_thresholds import load
    from palmvector.vision.detector import HandDetector
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, nargs="?", default=Path(UP))
    args = parser.parse_args()
    frames, times, _ = load(args.clip)
    original, ca = replay(frames,times,False,HandDetector)
    rotated, cb = replay(frames,times,True,HandDetector)
    out = Path("outputs") / ("rotation180_" + args.clip.stem)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"Original usable {len(original)}/{len(frames)}. Exclusions {dict(ca)}",
             f"Rotated usable {len(rotated)}/{len(frames)}. Exclusions {dict(cb)}",
             f"Matched usable frames {len(original.keys() & rotated.keys())}/{len(frames)}."]
    lines += compare(original, rotated, times, out)
    print(*lines, sep="\n")
    report = Path("docs/experiment_11.md")
    report.parent.mkdir(exist_ok=True)
    text = """# Experiment 11 — Controlled thumb rotation

A right-hand thumbs-up clip was replayed twice with fresh detector instances.
The second pass rotated each frame 180 degrees without interpolation.
Measurements use the same frame indices across both passes, the current detector
settings and a five-pixel minimum projected thumb length. A separate control
rotates the original world landmarks directly to isolate the geometry calculation.

""" + "\n".join("- " + line for line in lines) + """

One recording tests sensitivity to image rotation. It cannot establish
classification accuracy, generalization or performance on physical thumbs-down gestures.
"""
    if report.exists():
        report = out / "experiment_11.md"
    report.write_text(text, encoding="utf8")
    print("Report:", report, "Local diagnostics:", out)


if __name__ == "__main__":
    main()
