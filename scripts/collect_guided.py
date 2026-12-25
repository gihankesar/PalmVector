"""Guided single-hand pilot. Run python -m scripts.collect_guided --help."""
import argparse
import csv
from pathlib import Path
import time
import uuid

import numpy as np

from palmvector.geometry.anatomical import FEATURE_NAMES, SCHEMA, anatomical_vector

POSES = {
    "G01": ("Open Palm", "Show your palm. Extend all FIVE fingers."),
    "G02": ("Fist", "Curl all FOUR fingers tightly. Thumb rests outside."),
    "G03": ("Point", "Index finger up. Fold the other fingers and thumb."),
    "G04": ("V Sign", "Spread index and middle fingers. Fold the rest."),
    "G05": ("Four Fingers", "Extend four fingers. Fold thumb across palm."),
    "G06": ("Thumbs Up", "Curl four fingers. Point the thumb UP."),
    "G07": ("Thumbs Down", "Curl four fingers. Point the thumb DOWN."),
    "G08": ("OK Sign", "Touch thumb and index tips. Extend the other three."),
}
WINDOW = "PalmVector | Guided pilot"


def measure(hands, side, width, height, tick):
    row = dict(timestamp_ms=tick, status="missing", side="", thumb_x=None, thumb_y=None)
    row.update(dict.fromkeys(FEATURE_NAMES))
    if not hands:
        return row
    hand = hands[0]
    row["side"] = hand.handedness
    if hand.handedness != side:
        row["status"] = "side_mismatch"
        return row
    v = anatomical_vector(hand.world, side)
    if v is None or v.shape != (31,) or not np.isfinite(v).all():
        row["status"] = "invalid_geometry"
        return row
    row.update(zip(FEATURE_NAMES, v))
    row["status"] = "ok"
    d = (hand.image[4, :2] - hand.image[2, :2]) * [width, height]
    n = np.linalg.norm(d)
    if np.isfinite(n) and n >= 5:
        row["thumb_x"], row["thumb_y"] = d/n
    return row


def quality(rows, pose):
    valid = [r for r in rows if r["status"] == "ok"]
    warnings = []
    if len(valid) < 10:
        warnings.append("Fewer than 10 usable frames")
    if pose in ("G06", "G07"):
        sign = -1 if pose == "G06" else 1
        ys = [r["thumb_y"] for r in valid if r["thumb_y"] is not None]
        if not ys or sum(sign*y > 0 for y in ys) < len(valid)/2:
            warnings.append("Check thumb direction")
    return len(valid), warnings


def save(root, meta, rows, decision):
    trial = uuid.uuid4().hex
    root.mkdir(parents=True, exist_ok=True)
    target = root / (trial+".csv")
    info = dict(**meta, schema=SCHEMA, trial=trial, decision=decision)
    tmp = target.with_suffix(".tmp")
    with tmp.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*info, *rows[0]])
        writer.writeheader()
        for row in rows:
            writer.writerow({**info, **row})
    tmp.replace(target)
    return target


def show(cv, image, lines):
    panel = cv.resize(cv.flip(image, 1), (640,480))
    panel = cv.copyMakeBorder(panel, 0, 160, 0, 0, cv.BORDER_CONSTANT, value=(32,24,18))
    for i, line in enumerate(lines):
        color = (125,240,185) if i in (0,3) else (240,240,240)
        cv.putText(panel, line, (12, 505+29*i), cv.FONT_HERSHEY_SIMPLEX,
                   .55, color, 1, cv.LINE_AA)
    cv.imshow(WINDOW, panel)
    key = cv.waitKey(1) & 255
    if key in (27, ord('q')) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE)<1:
        return "quit"
    return chr(key).lower()


def run(args):
    import cv2 as cv
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    plan = [(rep, code) for rep in range(1,args.rounds+1) for code in args.poses]
    root = Path("datasets/pilot")
    try:
        with Camera() as camera:
            for index, (rep, code) in enumerate(plan, 1):
                label, cue = POSES[code]
                header = [f"{index}/{len(plan)}   {args.hand} hand   {code}   {label}", cue]
                while True:
                    deadline = None
                    while True:
                        frame = camera.read()
                        if deadline is None:
                            prompt = "Relax, form the pose, then press SPACE."
                        else:
                            remain = deadline-time.monotonic()
                            if remain <= 0:
                                break
                            prompt = f"Hold still. Starting in {remain:.1f}s"
                        key = show(cv, frame.image, header+[prompt, "Q quit"])
                        if key == "quit":
                            return
                        if key == " " and deadline is None:
                            deadline = time.monotonic()+3
                    rows, previews = [], []
                    # Fresh detector per attempt keeps tracking history separate.
                    with HandDetector() as detector:
                        while True:
                            frame = camera.read()
                            if not rows:
                                start = frame.timestamp_ms
                            tick = frame.timestamp_ms-start
                            if tick >= 2000:
                                break
                            im = frame.image
                            hands, _ = detector.detect(im, frame.timestamp_ms)
                            rows.append(measure(hands,args.hand,im.shape[1],im.shape[0],tick))
                            if tick >= len(previews)*650 and len(previews)<3:
                                previews.append(im.copy())
                            if show(cv, im, header+[f"Recording {tick/1000:.1f} / 2 s",
                                                   rows[-1]["status"],"Q quit"])=="quit":
                                return
                    count, warnings = quality(rows,code)
                    while True:
                        pic = previews[int(time.monotonic()*2)%len(previews)]
                        key = show(cv,pic,header+[f"REVIEW   {count}/{len(rows)} usable",
                            " | ".join(warnings) or "Check the pose and label before accepting.",
                            "A accept   R retake   S skip   Q quit"])
                        if key=="quit":
                            return
                        if key in ("s","r") or (key=="a" and count):
                            break
                    decision = {"a":"accepted","r":"retake","s":"skipped"}[key]
                    meta = dict(participant=args.participant,session=args.session,
                                hand=args.hand,lighting=args.lighting,round_id=rep,
                                pose=code,label=label)
                    path = save(root,meta,rows,decision)
                    print(code, decision, f"{count}/{len(rows)} usable", path)
                    if key!="r":
                        break
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--participant",required=True)
    p.add_argument("--session",required=True)
    p.add_argument("--hand",choices=("Left","Right"),required=True)
    p.add_argument("--lighting",default="normal")
    p.add_argument("--poses",nargs="+",choices=list(POSES),default=list(POSES))
    p.add_argument("--rounds",type=int,default=1)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("rounds must be positive")
    run(args)
