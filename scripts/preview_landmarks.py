"""Real-time hand landmark visualization."""

from time import perf_counter

import cv2

from palmvector.vision.camera import Camera
from palmvector.vision.detector import HandDetector


CONNECTIONS = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),

    # Index finger
    (5, 6), (6, 7), (7, 8),

    # Middle finger
    (9, 10), (10, 11), (11, 12),

    # Ring finger
    (13, 14), (14, 15), (15, 16),

    # Little finger
    (17, 18), (18, 19), (19, 20),

    # Palm
    (0, 5), (5, 9), (9, 13),
    (13, 17), (17, 0),
)


def draw_hand(image, hand):

    height, width = image.shape[:2]

    points = [
        (int(x * width), int(y * height))
        for x, y, z in hand.image
    ]

    # Draw bones
    for start, end in CONNECTIONS:
        cv2.line(
            image,
            points[start],
            points[end],
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    # Draw joints
    for point in points:
        cv2.circle(
            image, point, 4,
            (0, 0, 255), -1,
            cv2.LINE_AA,
        )


def main():

    window = "PalmVector - Hand Tracking"

    try:
        with Camera() as camera, HandDetector() as detector:

            start = perf_counter()
            frame_count = 0
            fps = 0.0

            while True:

                frame = camera.read()

                hands, detection_ms = detector.detect(
                    frame.image,
                    frame.timestamp_ms,
                )

                image = frame.image.copy()

                for hand in hands:
                    draw_hand(image, hand)

                image = cv2.flip(image, 1)

                frame_count += 1
                elapsed = perf_counter() - start

                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    start = perf_counter()

                status = "No hand"

                if hands:
                    hand = hands[0]

                    status = (
                        f"{hand.handedness} | "
                        f"{hand.handedness_score:.2%}"
                    )

                metrics = [
                    f"FPS: {fps:.1f}",
                    f"Detection: {detection_ms:.2f} ms",
                    f"Capture: {frame.capture_ms:.2f} ms",
                    f"Hand: {status}",
                ]

                for i, text in enumerate(metrics):
                    cv2.putText(
                        image,
                        text,
                        (15, 30 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow(window, image)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                if cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()