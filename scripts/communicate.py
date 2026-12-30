"""Local gesture demonstration with optional offline speech. Run from the PalmVector root."""
import argparse
import csv
import json
from pathlib import Path

from palmvector.communication import MessageGate
from palmvector.speech import Speaker
from scripts.live_hybrid import TRAIN, POSES, Hybrid, load, measure, name, panel, predict

WINDOW = "PalmVector | Messages"


def phrases():
    data = json.loads(Path("config/messages.json").read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) != set(POSES):
        raise ValueError("Provide exactly G01 through G08 in config/messages.json")
    for key, value in data.items():
        if not isinstance(value,str) or not 1 <= len(value.strip()) <= 40 or not value.isprintable():
            raise ValueError(f"{key} needs a printable phrase of 1 to 40 characters")
    return {key:value.strip() for key,value in data.items()}


def replay(path, messages):
    # Each hold starts armed. Day 9 static logs lack hand-removal intervals.
    with path.open(encoding="utf-8-sig",newline="") as f:
        groups = {}
        for r in csv.DictReader(f):
            groups.setdefault(r["hold"],[]).append(r)
    if not groups:
        raise ValueError("Empty stability log")
    for ms in (400,600,800):
        correct = wrong = missed = 0
        for rows in groups.values():
            gate = MessageGate(messages,hold_ms=ms)
            for row in rows:
                raw = row["raw"]
                event = gate.update(int(row["ms"]),row["hand"],raw,
                                    "ok" if raw in messages else "unavailable")
                if event:
                    if event == row["expected"]:
                        correct += 1
                    else:
                        wrong += 1
                    break
            else:
                missed += 1
        print(f"{ms} ms | independent holds={len(groups)} correct={correct} wrong={wrong} missed={missed}")


def run(messages, voice=False):
    import cv2 as cv
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    _, slots, x = load(TRAIN)
    model = Hybrid().fit(x,[s[2] for s in slots.values()]).model
    gate = MessageGate(messages)
    speaker = Speaker(voice)
    count, text = 0, "Ready"
    try:
        with Camera() as camera, HandDetector() as detector:
            while True:
                frame = camera.read()
                tick, image = int(frame.timestamp_ms), frame.image
                hands,_ = detector.detect(image,tick)
                side = hands[0].handedness if hands else ""
                row = measure(hands,side,image.shape[1],image.shape[0],tick)
                if hands and (len(hands)!=1 or side not in ("Left","Right")):
                    row["status"] = "ambiguous_hand"
                _,_,raw,reason = predict(model,row)
                locked, absent = gate.locked, gate.absent
                event = gate.update(tick,side,raw,reason)
                if locked and not gate.locked:
                    print(f"Unlocked at {tick} ms | no hand detected for {tick-absent} ms")
                if event:
                    count += 1
                    text = messages[event]
                    queued = speaker.submit(count, text)
                    print(f"Message {count} | {event} | {side} | {tick} ms | voice queued={queued}")
                if gate.locked:
                    state = "Locked  |  Remove hand until Ready"
                elif gate.candidate:
                    state = f"Hold   {gate.progress:.0%}   |   {messages[raw]}"
                else:
                    state = "Ready  |  Hold one gesture for 0.6 s"
                detail = f"Vote5: {name(gate.display)}   {side}    Messages: {count}"
                status = ("error" if speaker.failed else "on") if speaker.enabled else "off"
                prompt = f"V voice {status}    C clear text    Q exit"
                view = panel(cv.flip(image,1), text, detail, state, prompt)
                cv.imshow(WINDOW,view)
                key = cv.waitKey(1) & 255
                if key in (27,81,113) or cv.getWindowProperty(WINDOW,cv.WND_PROP_VISIBLE)<1:
                    break
                if key in (86,118):
                    speaker.toggle()
                if key in (67,99):
                    text = "Cleared"
    finally:
        cv.destroyAllWindows()
        speaker.close()
    print("Total confirmed messages:",count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path,help="Day 9 static stability CSV")
    parser.add_argument("--voice", action="store_true", help="Start with offline Windows speech enabled")
    args = parser.parse_args()
    if args.replay:
        replay(args.replay, phrases())
    else:
        run(phrases(), args.voice)
