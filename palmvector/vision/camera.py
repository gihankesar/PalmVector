"""Camera acquisition and resource management for PalmVector."""

from dataclasses import dataclass
from time import monotonic_ns, perf_counter_ns

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    """A captured BGR frame with timing information."""

    image: np.ndarray
    timestamp_ms: int
    capture_ms: float


class Camera:
    """Manage webcam acquisition using OpenCV."""

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
    ):
        self.index = index
        self.width = width
        self.height = height

        self._capture = None
        self._previous_timestamp = -1

    def open(self):
        """Initialize the webcam."""

        if self._capture is not None:
            return

        capture = cv2.VideoCapture(self.index)

        try:
            if not capture.isOpened():
                raise RuntimeError(
                    f"Cannot open camera {self.index}. "
                    "Check camera permissions or availability."
                )

            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        except BaseException:
            capture.release()
            raise

        self._capture = capture

    def read(self) -> CameraFrame:
        """Capture a frame and measure acquisition time."""

        if self._capture is None:
            raise RuntimeError("Camera is not open.")

        start = perf_counter_ns()

        success, image = self._capture.read()

        capture_ms = (perf_counter_ns() - start) / 1e6

        if not success or image is None or image.size == 0:
            raise RuntimeError("Camera disconnected or frame unavailable.")

        timestamp = monotonic_ns() // 1_000_000

        timestamp = max(
            timestamp,
            self._previous_timestamp + 1,
        )

        self._previous_timestamp = timestamp

        return CameraFrame(
            image=image,
            timestamp_ms=timestamp,
            capture_ms=capture_ms,
        )

    def close(self):
        """Release camera resources."""

        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
