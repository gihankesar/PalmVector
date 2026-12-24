"""PalmVector detector sweep. Run from project root with python -m scripts.sweep_detector."""
from pathlib import Path
from itertools import product
import csv
import time
import numpy as np

CLIPS = {
    "palm": "angle_0_normal_20261222_224445_144337.npz",
    "fist": "angle_0_fist_right_20261224_222629_486857.npz",
    "no_hand": "angle_0_no_hand_20261224_222927_647197.npz",
}


def summarize(kind, hits, times, latency):
    h = np.asarray(hits, dtype=bool)
    first = np.flatnonzero(h)
    positive = kind != "no_hand"
    pct = round(100 * h.mean(), 2)
    return dict(frames=len(h), detected=int(h.sum()),
                coverage_pct=pct if positive else None,
                false_positive_pct=None if positive else pct,
                first_hit_clip_ms=int(times[first[0]]) if positive and first.size else None,
                losses=int(np.sum(h[:-1] & ~h[1:])) if positive and first.size else None,
                median_ms=round(float(np.median(latency)), 2),
                p95_ms=round(float(np.percentile(latency, 95)), 2))


def run(kind, frames, times, detection, presence):
    import cv2
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="models/hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=detection,
        min_hand_presence_confidence=presence, min_tracking_confidence=0.5)
    hits, latency = [], []
    with vision.HandLandmarker.create_from_options(options) as detector:
        for frame, tick in zip(frames, times, strict=True):
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            start = time.perf_counter_ns()
            result = detector.detect_for_video(image, int(tick))
            latency.append((time.perf_counter_ns()-start)/1e6)
            hits.append(bool(result.hand_landmarks))
    return summarize(kind, hits, times, latency)


def main():
    from scripts.replay_thresholds import load
    paths = {k: Path("recordings") / v for k, v in CLIPS.items()}
    for path in [*paths.values(), Path("models/hand_landmarker.task")]:
        if not path.is_file():
            raise FileNotFoundError(path)
    configs = list(product((0.2, 0.3, 0.4, 0.5), (0.3, 0.4, 0.5)))
    results = {}
    for kind, path in paths.items():
        frames, times, meta = load(path)
        for d, p in configs:
            print(f"{kind} detection={d} presence={p}", flush=True)
            results[kind,d,p] = run(kind, frames, times, d, p)
        del frames
    rows = []
    for d,p in configs:
        row = dict(detection=d, presence=p, tracking=0.5)
        for kind in paths:
            for key, value in results[kind,d,p].items():
                if kind == "no_hand" and key in ("coverage_pct","first_hit_clip_ms","losses"):
                    continue
                if kind != "no_hand" and key == "false_positive_pct":
                    continue
                row[f"{kind}_{key}"] = value
        rows.append(row)
    out = Path("outputs/detector_sweep.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Det Pres Palm% Fist% FirstFist_ms FalseFrames")
    for r in rows:
        print(r["detection"], r["presence"], r["palm_coverage_pct"],
              r["fist_coverage_pct"], r["fist_first_hit_clip_ms"], r["no_hand_detected"])
    print("Saved", out)


if __name__ == "__main__":
    main()
