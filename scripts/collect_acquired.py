"""Guided single-hand pilot. Run python -m scripts.collect_acquired --help."""
import argparse
from pathlib import Path
import time

from scripts.collect_guided import POSES
from scripts.collect_guided import measure, quality, save, show

WAIT_MS = 5000
SAMPLE_MS = 2000


def phase(tick, start, valid):
    if start is None:
        if tick >= WAIT_MS:
            return "timeout", None
        if not valid:
            return "acquisition", None
        start = tick
    return ("sample" if tick-start < SAMPLE_MS else "done"), start


def review(rows, code):
    sample = [r for r in rows if r["phase"] == "sample"]
    if not sample:
        return 0, 0, ["Acquisition timed out"]
    count, warnings = quality(sample, code)
    if count < 20 or count / len(sample) < .80:
        warnings = ["Need 20 usable and 80% coverage"]
    return count, len(sample), warnings


def run(args):
    import cv2 as cv
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    plan = [(rep, code) for rep in range(1,args.rounds+1) for code in args.poses]
    root = Path("datasets/acquired")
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
                    sample_start = None
                    # Fresh detector per attempt keeps tracking history separate.
                    with HandDetector() as detector:
                        while True:
                            frame = camera.read()
                            if not rows:
                                start = frame.timestamp_ms
                            tick = frame.timestamp_ms-start
                            state, _ = phase(tick, sample_start, False)
                            if state in ("timeout", "done"):
                                break
                            im = frame.image
                            hands, _ = detector.detect(im, frame.timestamp_ms)
                            row = measure(hands, args.hand, im.shape[1], im.shape[0], tick)
                            state, sample_start = phase(tick, sample_start, row["status"] == "ok")
                            offset = None if sample_start is None else tick-sample_start
                            row.update(phase=state, sample_ms=offset)
                            rows.append(row)
                            if offset is None:
                                message = f"Finding hand {tick/1000:.1f} / 5 s"
                            else:
                                message = f"Recording {offset/1000:.1f} / 2 s"
                                if offset >= len(previews)*650 and len(previews)<3:
                                    previews.append(im.copy())
                            if show(cv, im, header+[message, row["status"], "Q quit"])=="quit":
                                return
                    count, total, warnings = review(rows, code)
                    if not previews:
                        previews.append(im.copy())
                    print(f"{code} acquisition_ms={sample_start} sample={count}/{total} "
                          f"whole_attempt={count}/{len(rows)}")
                    controls = ("R retake   S skip   Q quit" if warnings else
                                "A accept   R retake   S skip   Q quit")
                    while True:
                        pic = previews[int(time.monotonic()*2)%len(previews)]
                        key = show(cv,pic,header+[f"REVIEW   {count}/{total} usable",
                            " | ".join(warnings) or "Check the pose and label before accepting.",
                            controls])
                        if key=="quit":
                            return
                        if key in ("s","r") or (key=="a" and not warnings):
                            break
                    decision = {"a":"accepted","r":"retake","s":"skipped"}[key]
                    meta = dict(participant=args.participant,session=args.session,
                                hand=args.hand,lighting=args.lighting,round_id=rep,
                                pose=code,label=label,acquisition_ms=sample_start)
                    path = save(root,meta,rows,decision)
                    print(code, decision, f"{count}/{total} usable", path)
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
