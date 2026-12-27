"""MediaPipe hand landmark detection."""

from pathlib import Path
from time import perf_counter_ns

import cv2
import mediapipe as mp
import numpy as np

from .landmarks import HandLandmarks


MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "hand_landmarker.task"
)


class HandDetector:
    """Detect hand landmarks using MediaPipe."""

    def __init__(self, model_path=MODEL_PATH, num_hands=1):

        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand landmark model missing: {model_path}"
            )

        vision = mp.tasks.vision

        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            # Provisional configuration from detector sweep.
            min_hand_detection_confidence=0.2,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self._detector = (
            vision.HandLandmarker.create_from_options(options)
        )

    def detect(self, image, timestamp_ms):

        height, width = image.shape[:2]

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        start = perf_counter_ns()

        result = self._detector.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        detection_ms = (perf_counter_ns() - start) / 1e6

        hands = []

        for image_points, world_points, categories in zip(
            result.hand_landmarks,
            result.hand_world_landmarks,
            result.handedness,
            strict=True,
        ):

            image_array = np.array(
                [[p.x, p.y, p.z] for p in image_points],
                dtype=float,
            )

            world_array = np.array(
                [[p.x, p.y, p.z] for p in world_points],
                dtype=float,
            )

            category = categories[0]

            hands.append(
                HandLandmarks(
                    image=image_array,
                    world=world_array,
                    handedness=category.category_name,
                    handedness_score=category.score,
                    width=width,
                    height=height,
                )
            )

        return hands, detection_ms

    def close(self):
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()