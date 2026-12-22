"""Replay one stationary, hand-present PalmVector NPZ. Run from repository root."""
import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as data:
        frames = data["frames"]
        times = data["timestamps_ms"]
        brightness = data["brightness"]
        meta = dict(clip=path.name, angle=data["angle"].item(),
                    lighting=data["lighting"].item())
    n = len(frames)
    if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8
            or n < 2 or min(frames.shape) == 0):
        raise ValueError("Expected at least two BGR uint8 frames")
    if (times.shape != (n,) or times.dtype.kind not in "iu" or times[0] < 0
            or np.any(times[1:] <= times[:-1])):
        raise ValueError("Expected one strictly increasing timestamp per frame")
    if brightness.shape != (n,) or not np.isfinite(brightness).all():
        raise ValueError("Invalid brightness data")
    meta.update(mean_brightness=float(brightness.mean()),
                recorded_fps=(n-1)*1000/int(times[-1]-times[0]),
                max_gap_ms=int(np.diff(times).max()))
    return frames, times, meta


def infer(frames, times, threshold, model):
    import cv2
    import mediapipe as mp
    from palmvector.geometry.local_geometry import extract_local
    from palmvector.geometry.articulation import extract

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=threshold,
        min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    # A fresh VIDEO instance prevents tracking state leaking between runs.
    with vision.HandLandmarker.create_from_options(options) as detector:
        for frame, t in zip(frames, times, strict=True):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            start = perf_counter_ns()
            result = detector.detect_for_video(image, int(t))
            ms = (perf_counter_ns() - start) / 1e6
            pixels = local = pip = None
            if result.hand_landmarks:
                pixels = np.array([(p.x, p.y) for p in result.hand_landmarks[0]])
                pixels *= [frame.shape[1], frame.shape[0]]
                if result.hand_world_landmarks:
                    world = [(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]]
                    basis = extract_local(world)
                    features = extract(world)
                    if basis is not None:
                        local = basis.coordinates
                    if features is not None:
                        pip = features.pip[0]
            yield int(t), ms, pixels, local, pip


def rms(steps):
    return float(np.sqrt(np.mean(steps))) if steps else None


def summarize(rows):
    previous = [None, None]
    steps = [[], []]
    latency, pip_values = [], []
    hits = losses = 0
    first = None
    for t, ms, pixels, local, pip in rows:
        latency.append(ms)
        if pixels is not None:
            hits += 1
            if first is None:
                first = t
        elif previous[0] is not None:
            losses += 1
        if pip is not None:
            pip_values.append(pip)
        for k, current in enumerate((pixels, local)):
            if current is not None and previous[k] is not None:
                delta = current - previous[k]
                steps[k].append(np.mean(np.sum(delta**2, axis=1)))
            previous[k] = current
    n = len(latency)
    return dict(frames=n, detected=hits, coverage_pct=100*hits/n,
                losses=losses, first_hit_clip_ms=first,
                pixel_pairs=len(steps[0]), rms_step_px=rms(steps[0]),
                local_pairs=len(steps[1]), rms_step_palm_widths=rms(steps[1]),
                pip_frames=len(pip_values),
                index_pip_sd_deg=np.std(pip_values) if len(pip_values)>1 else None,
                median_inference_ms=np.median(latency),
                p95_inference_ms=np.percentile(latency, 95))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    args = parser.parse_args()
    model = Path("models/hand_landmarker.task")
    if not model.is_file():
        parser.error("Missing models/hand_landmarker.task. Run from PalmVector root.")
    frames, times, meta = load(args.clip)
    print(frames.shape, meta)
    results = []
    for threshold in (0.3, 0.4, 0.5):
        stats = summarize(infer(frames, times, threshold, model))
        results.append(dict(**meta, threshold=threshold, **stats))
        print(f"{threshold:.1f}: {stats['detected']}/{len(frames)} frames, "
              f"{stats['losses']} losses, median {stats['median_inference_ms']:.2f} ms")
    output = Path("outputs") / (args.clip.stem + "_thresholds.csv")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print("Saved", output)


if __name__ == "__main__":
    main()
