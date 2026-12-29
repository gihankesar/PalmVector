"""Guided live comparison or offline replay of this script's CSV."""
import argparse
import csv
from datetime import datetime
from itertools import groupby
from pathlib import Path
from statistics import median

from palmvector.ml.stability import Filters, METHODS
from scripts.live_hybrid import TRAIN, POSES, Hybrid, load, measure, name, panel, predict

PLAN = [(side, code) for side in ("Right", "Left") for code in POSES]
WINDOW = "PalmVector | Stability"
FIELDS = ["hold","ms","hand","expected","reason",*METHODS]


def summarize(path):
    with path.open(encoding="utf-8", newline="") as f:
        groups = [list(g) for _,g in groupby(csv.DictReader(f),lambda r:r["hold"])]
    if not groups:
        print("No completed holds")
        return
    print("Correct frames per hold:", *METHODS)
    totals = {m: [0,0,[]] for m in METHODS}
    n = 0
    for rows in groups:
        target = rows[0]["expected"]
        filt = Filters()
        series = [filt.update(int(r["ms"]),r["hand"],r["raw"]) for r in rows]
        n += len(rows)
        counts = []
        for m in METHODS:
            seq = [item[m] for item in series]
            count = seq.count(target)
            counts.append(f"{count}/{len(rows)}")
            totals[m][0] += count
            totals[m][1] += sum(a!=b for a,b in zip(seq,seq[1:])) - int(seq[0]=="Pending" and any(v!="Pending" for v in seq))
            if count:
                totals[m][2].append(int(rows[seq.index(target)]["ms"]))
        print(rows[0]["hand"],target,*counts)
    print(f"Completed {len(groups)}/{len(PLAN)} holds, {n} frames")
    for m,(correct,switches,delays) in totals.items():
        delay = f"{median(delays):.0f}" if delays else "NA"
        print(f"{m:8} correct={correct/n:.1%} changes={switches} "
              f"median_first_correct_ms={delay} missed_holds={len(groups)-len(delays)}")


def run():
    import cv2 as cv
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    identity, slots, x = load(TRAIN)
    model = Hybrid().fit(x,[v[2] for v in slots.values()]).model
    path = Path("outputs/stability") / datetime.now().strftime("%Y%m%d_%H%M%S_%f.csv")
    path.parent.mkdir(parents=True,exist_ok=True)
    print("Training",identity,"Log",path)
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        try:
            with Camera() as camera, HandDetector() as detector:
                for index,(side,target) in enumerate(PLAN,1):
                    start = None
                    rows = []
                    filt = Filters()
                    while True:
                        frame = camera.read()
                        tick, image = int(frame.timestamp_ms), frame.image
                        if start is not None and tick >= start+2000:
                            if rows:
                                writer.writerows(rows)
                                stream.flush()
                                break
                            start = None
                        hands,_ = detector.detect(image,tick)
                        row = measure(hands,side,image.shape[1],image.shape[0],tick)
                        if len(hands)>1:
                            row["status"] = "ambiguous_hand"
                        _,_,code,reason = predict(model,row)
                        state = "SPACE to start" if start is None else "Get ready"
                        if start is not None and tick >= start:
                            state = "HOLD"
                            outputs = filt.update(tick,side,code)
                            rows.append(dict(hold=index,ms=tick-start,hand=side,
                                             expected=target,reason=reason,**outputs))
                        # Hide predictions while measuring so the user follows only the cue.
                        info = "Keep still" if state == "HOLD" else f"Preview: {name(code)}  {reason}"
                        view = panel(cv.flip(image,1), f"{index}/16   {side}   {name(target)}",
                                     POSES[target][1], info, state+"    |    Q exit")
                        cv.imshow(WINDOW,view)
                        key = cv.waitKey(1) & 255
                        if key in (27,81,113) or cv.getWindowProperty(WINDOW,cv.WND_PROP_VISIBLE)<1:
                            return path
                        if key == 32 and start is None:
                            start = tick+1000
        finally:
            cv.destroyAllWindows()
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path)
    args = parser.parse_args()
    summarize(args.replay or run())
