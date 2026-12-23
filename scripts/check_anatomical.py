"""Check extraction coverage on stationary recordings. No training data is saved."""
import argparse
from pathlib import Path
import numpy as np
from scripts.replay_thresholds import load
from palmvector.vision.detector import HandDetector
from palmvector.geometry.anatomical import anatomical_vector, SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", required=True, choices=("Left", "Right"))
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.clips:
        frames, times, _ = load(path)
        missing = mismatch = invalid = valid = 0
        with HandDetector() as detector:
            for image, t in zip(frames, times, strict=True):
                hands, _ = detector.detect(image, int(t))
                if not hands:
                    missing += 1
                    continue
                hand = hands[0]
                if hand.handedness != args.hand:
                    mismatch += 1
                    continue
                v = anatomical_vector(hand.world, hand.handedness)
                if v is None:
                    invalid += 1
                    continue
                if v.shape != (31,) or not np.isfinite(v).all():
                    raise ValueError(f"Malformed feature vector at {t} ms")
                norms = np.linalg.norm(v[:12].reshape(4,3), axis=1)
                np.testing.assert_allclose(norms, 1, atol=1e-8)
                valid += 1
        print(f"{path.name} {SCHEMA}: valid={valid}/{len(frames)}, "
              f"missing={missing}, side_mismatch={mismatch}, invalid={invalid}")
        del frames


if __name__ == "__main__":
    main()
