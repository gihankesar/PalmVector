"""Lossless experimental webcam recording."""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from palmvector.vision.camera import Camera


def record_sequence(
    angle: int,
    lighting: str,
    duration: float = 5.0,
    output_dir="recordings",
):
    """Record original BGR frames and capture timestamps."""

    if duration <= 0:
        raise ValueError("Duration must be positive.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    frames = []
    timestamps = []
    brightness = []

    window = "PalmVector - Experimental Recorder"

    try:
        with Camera() as camera:

            print("Press SPACE to start recording.")
            print("Press Q to cancel.")

            recording = False
            start_ms = None

            while True:

                frame = camera.read()
                image = frame.image

                preview = cv2.flip(image, 1)

                if recording:

                    elapsed = (
                        frame.timestamp_ms - start_ms
                    ) / 1000

                    if elapsed >= duration:
                        break

                    frames.append(image.copy())
                    timestamps.append(
                        frame.timestamp_ms - start_ms
                    )

                    gray = cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2GRAY,
                    )

                    brightness.append(float(gray.mean()))

                    status = (
                        f"Recording: {elapsed:.1f}"
                        f" / {duration:.1f}s"
                    )

                else:
                    status = "SPACE: Start | Q: Cancel"

                cv2.putText(
                    preview,
                    status,
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow(window, preview)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("Recording cancelled.")
                    return None

                if key == 32 and not recording:
                    recording = True
                    start_ms = frame.timestamp_ms

                if cv2.getWindowProperty(
                    window,
                    cv2.WND_PROP_VISIBLE,
                ) < 1:
                    return None

    finally:
        cv2.destroyAllWindows()

    if not frames:
        raise RuntimeError("No frames recorded.")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = (
        f"angle_{angle}_{lighting}_{timestamp}.npz"
    )

    path = output / filename

    np.savez_compressed(
        path,
        frames=np.stack(frames),
        timestamps_ms=np.asarray(
            timestamps, dtype=np.int64
        ),
        brightness=np.asarray(brightness),
        angle=angle,
        lighting=lighting,
    )

    print("\nRecording completed.")
    print(f"Frames: {len(frames)}")
    print(f"Mean brightness: {np.mean(brightness):.2f}")
    print(f"File size: {path.stat().st_size / 1e6:.2f} MB")
    print(f"Saved: {path}")

    return path