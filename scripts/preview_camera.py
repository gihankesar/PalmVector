"""Live webcam preview and performance monitoring."""

from time import perf_counter

import cv2

from palmvector.vision.camera import Camera


def main():
    try:
        with Camera() as camera:

            start = perf_counter()
            frame_count = 0
            fps = 0.0

            while True:
                frame = camera.read()

                image = cv2.flip(frame.image, 1)

                frame_count += 1
                elapsed = perf_counter() - start

                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    start = perf_counter()

                height, width = image.shape[:2]

                cv2.putText(
                    image,
                    f"FPS: {fps:.1f}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    image,
                    f"Capture: {frame.capture_ms:.2f} ms",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    image,
                    f"Resolution: {width}x{height}",
                    (15, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("PalmVector - Camera Preview", image)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                if (
                    cv2.getWindowProperty(
                        "PalmVector - Camera Preview",
                        cv2.WND_PROP_VISIBLE,
                    )
                    < 1
                ):
                    break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
