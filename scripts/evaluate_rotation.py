"""Controlled rotational robustness evaluation."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.replay_thresholds import load, infer, summarize


ROTATIONS = (0, 90, 180, 270)
THRESHOLDS = (0.3, 0.4, 0.5)


def rotate_frames(frames, angle):

    if angle not in ROTATIONS:
        raise ValueError("Unsupported rotation.")

    rotated = np.rot90(
        frames,
        k=-(angle // 90),
        axes=(1, 2),
    )

    return np.ascontiguousarray(rotated)


def evaluate(clip, model):

    frames, times, meta = load(clip)

    results = []

    original_sum = frames.sum(dtype=np.uint64)

    for angle in ROTATIONS:

        rotated = rotate_frames(frames, angle)

        if rotated.sum(dtype=np.uint64) != original_sum:
            raise RuntimeError("Pixel sum changed.")

        print(f"\nRotation: {angle} degrees")
        print(f"Frame shape: {rotated.shape}")

        for threshold in THRESHOLDS:

            stats = summarize(
                infer(rotated, times, threshold, model)
            )

            results.append(
                dict(
                    **meta,
                    rotation_deg=angle,
                    threshold=threshold,
                    **stats,
                )
            )

            print(
                f"Threshold {threshold:.1f} | "
                f"Coverage: {stats['coverage_pct']:.2f}% | "
                f"Losses: {stats['losses']} | "
                f"PIP SD: {stats['index_pip_sd_deg']}"
            )

        del rotated

    output = Path("outputs")
    output.mkdir(exist_ok=True)

    path = output / f"{clip.stem}_rotation.csv"

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved: {path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("clip", type=Path)

    args = parser.parse_args()

    model = Path("models/hand_landmarker.task")

    if not model.is_file():
        parser.error("MediaPipe model missing.")

    evaluate(args.clip, model)


if __name__ == "__main__":
    main()