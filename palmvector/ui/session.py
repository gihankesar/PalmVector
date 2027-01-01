"""Desktop session. Camera work never calls Tk."""
import json
import os
from collections import deque
from pathlib import Path
from queue import SimpleQueue
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import perf_counter

from palmvector.communication import MessageGate

CUSTOM = Path(os.getenv("LOCALAPPDATA") or Path.home()) / "PalmVector" / "phrases.json"


def validated(mapping, defaults):
    if not isinstance(mapping, dict) or set(mapping) != set(defaults):
        raise ValueError("Expected one phrase for each gesture.")
    result = {}
    for k, v in mapping.items():
        if not isinstance(v, str) or not 1 <= len(v.strip()) <= 40 or not v.isprintable():
            raise ValueError(f"{k} needs 1 to 40 printable characters.")
        result[k] = v.strip()
    return result


def save(mapping, defaults, path=CUSTOM):
    clean = validated(mapping, defaults)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(clean, f, ensure_ascii=False, indent=2)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return clean


def camera_stream(stop):
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    from scripts.live_hybrid import TRAIN, Hybrid, load, measure, predict
    _, slots, x = load(TRAIN)
    model = Hybrid().fit(x, [v[2] for v in slots.values()]).model
    if stop.is_set():
        return
    with Camera() as camera, HandDetector() as detector:
        while not stop.is_set():
            frame = camera.read()
            image, tick = frame.image, int(frame.timestamp_ms)
            hands, _ = detector.detect(image, tick)
            side = hands[0].handedness if hands else ""
            row = measure(hands,side,image.shape[1],image.shape[0],tick)
            if hands and (len(hands)!=1 or side not in ("Left","Right")):
                row["status"] = "ambiguous_hand"
            _, _, raw, reason = predict(model, row)
            yield tick, image[:,::-1,::-1].copy(), side, raw, reason


class Session:
    def __init__(self, phrases, source=camera_stream):
        self.source = source
        self.stop = Event()
        self.frames = deque(maxlen=1)
        self.events = SimpleQueue()
        self.gate = MessageGate(dict(phrases))
        self.worker = Thread(target=self.run, daemon=True)

    def run(self):
        start, count, fps = perf_counter(), 0, 0
        try:
            for tick, rgb, side, raw, reason in self.source(self.stop):
                if self.stop.is_set():
                    break
                event = self.gate.update(tick,side,raw,reason)
                if event:
                    self.events.put(("message", event))
                count += 1
                now = perf_counter()
                if now-start >= 1:
                    fps, start, count = round(count/(now-start)), now, 0
                g = self.gate
                self.frames.append((rgb,side,g.display,g.progress,g.locked,fps,reason))
        except Exception as exc:
            self.events.put(("error", str(exc) or type(exc).__name__))
        finally:
            self.events.put(("end", None))
