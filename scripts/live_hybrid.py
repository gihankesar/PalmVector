"""Live per-frame baseline and optional physical thumb checks. Q exits."""
import argparse
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from palmvector.ml.stability import Filters
from scripts.collect_guided import measure, FEATURE_NAMES, POSES
from scripts.evaluate_baseline import ROOT, load
from palmvector.ml.thumb_hybrid import Hybrid, resolve, THUMB, UNKNOWN

TRAIN = ROOT / "P001_S05_normal_Left_Right_2.csv"
CUES = [("UP", "G06"), ("SIDEWAYS", UNKNOWN), ("DOWN", "G07")]
WINDOW = "PalmVector | Live hybrid"


def predict(model, row):
    if row["status"] != "ok":
        return "-", None, "Unavailable", row["status"]
    x = np.array([[row[k] for k in FEATURE_NAMES]])
    scores = model.predict_proba(x)[0]
    i = scores.argmax()
    label = model.classes_[i]
    dx, dy = row["thumb_x"], row["thumb_y"]
    if label == THUMB and (dx is None or dy is None):
        return label, scores[i], UNKNOWN, "projection_missing"
    code = resolve(label, dx, dy)
    return label, scores[i], code, "sideways" if code == UNKNOWN else "ok"


def hit(expected, code, reason):
    return expected == code and reason == ("sideways" if expected == UNKNOWN else "ok")


def name(code):
    return POSES[code][0] if code in POSES else code




@lru_cache(maxsize=48)
def font(size, bold):
    for family in (("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else
                   ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default()


@lru_cache(maxsize=12)
def strip(width, title, detail, stats, prompt):
    image = Image.new("RGB", (width, 118), "#101c2d")
    draw = ImageDraw.Draw(image)
    for text, y, size, color, bold in [
        (title, 8, 23, "#ffffff", True),
        (detail, 40, 17, "#75e9c4", False),
        (stats, 65, 16, "#d1deed", False),
        (prompt, 90, 17, "#ffda86", True),
    ]:
        while size > 10 and draw.textlength(text,font=font(size,bold)) > width-28:
            size -= 1
        draw.text((14,y),text,font=font(size,bold),fill=color,anchor="lt")
    return np.asarray(image)[:,:,::-1]


def panel(view, *lines):
    return np.vstack((view, strip(view.shape[1], *lines)))


def display_code(filters, tick, detected, code, raw):
    if raw:
        return code
    return filters.update(tick, detected, code)["vote5"]


def main(guided, raw=False):
    raw = raw or guided
    mode = "Raw" if raw else "Vote5"
    filters = Filters()
    import cv2 as cv
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    identity, slots, x = load(TRAIN)
    model = Hybrid().fit(x, [v[2] for v in slots.values()]).model
    print("Training:", identity, len(x), "holds")
    plan = [(side, cue, expected) for side in ("Right","Left") for cue,expected in CUES]
    path = Path("outputs/live") / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Frame log:", path)
    index, start, results = 0, None, []
    times = []
    last = None
    fps = 0
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow("timestamp_ms side requested_hand cue expected shape score prediction reason thumb_x thumb_y capture_ms detector_ms prediction_ms pipeline_ms display_mode displayed".split())
        try:
            with Camera() as cam, HandDetector() as detector:
                while True:
                    t0 = perf_counter()
                    frame = cam.read()
                    tick, image = frame.timestamp_ms, frame.image
                    t1 = perf_counter()
                    hands, _ = detector.detect(image, tick)
                    t2 = perf_counter()
                    if start is not None and tick-start >= 2000:
                        print(side, cue, f"correct={sum(results)}/{len(results)} frames")
                        index += 1
                        start, results = None, []
                        stream.flush()
                        if index == len(plan):
                            break
                    detected = hands[0].handedness if hands else ""
                    side, cue, expected = plan[index] if guided else (detected, "", "")
                    row = measure(hands, side, image.shape[1], image.shape[0], tick)
                    if hands and (len(hands) != 1 or detected not in ("Left","Right")):
                        row["status"] = "ambiguous_hand"
                    label, score, code, reason = predict(model, row)
                    shown = display_code(filters, tick, detected, code, raw)
                    now = perf_counter()
                    timing = [(t1-t0)*1000,(t2-t1)*1000,(now-t2)*1000,(now-t0)*1000]
                    times.append(timing)
                    if last is not None and now > last:
                        fps = .85*fps + .15/(now-last) if fps else 1/(now-last)
                    last = now
                    active = start is not None and tick >= start
                    if active:
                        results.append(hit(expected, code, reason))
                    if active or not guided:
                        writer.writerow([tick, detected, side if guided else "", cue, expected,
                            label, score, code, reason, row["thumb_x"], row["thumb_y"], *timing, mode, shown])
                    view = cv.flip(image, 1)
                    prompt = "Q to exit"
                    if guided:
                        state = "SPACE to start" if start is None else ("HOLD" if active else "Get ready")
                        prompt = f"{index+1}/6   {side} thumb {cue}   |   {state}   |   Q exit"
                    title = f"{name(shown)}   {detected}   |   {mode}"
                    detail = (f"Raw: {name(code)}    Shape: {name(label)} {score:.0%}"
                              if score is not None else reason.replace("_", " "))
                    stats = f"{fps:.1f} FPS    Detector {timing[1]:.1f} ms    Prediction {timing[2]:.1f} ms"
                    cv.imshow(WINDOW, panel(view, title, detail, stats, prompt))
                    key = cv.waitKey(1) & 255
                    if key in (27, ord("q"), ord("Q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                        break
                    if guided and key == 32 and start is None:
                        start = tick + 1000
        finally:
            cv.destroyAllWindows()
    if times:
        for title, series in zip(("capture","detector","features + classifier","capture through prediction"),np.array(times).T):
            median, p95 = np.percentile(series,[50,95])
            print(f"{title}: median={median:.2f} p95={p95:.2f} ms")
    if guided:
        print(f"Completed {index}/6 holds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guided", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Disable Vote5. Guided runs always use raw predictions.")
    args = parser.parse_args()
    main(args.guided, args.raw)
