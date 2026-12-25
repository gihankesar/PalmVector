"""PalmVector timing diagnostic. Does not save frames or training samples."""
from time import perf_counter as clock
import numpy as np
from scripts.collect_guided import POSES, WINDOW, measure, show


def summarize(code, delay, stamps, timings, usable):
    samples = np.asarray(timings)
    fps = (len(stamps)-1)*1000/(stamps[-1]-stamps[0]) if len(stamps)>1 else 0
    print(f"{code} wait={delay}ms  {fps:.2f} FPS  usable={usable}/{len(stamps)}")
    print("  First detector call: %.1f ms" % samples[0,1])
    if len(samples)>1:
        names = ("camera", "detector", "geometry", "preview", "waitKey", "full_loop")
        for name, pair in zip(names,np.percentile(samples[1:], [50,95],axis=0).T):
            print(f"  {name:10} median={pair[0]:6.2f} p95={pair[1]:6.2f} ms")


class TimedUI:
    def __init__(self, cv, delay):
        self.cv, self.delay = cv, delay

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def waitKey(self, original):
        t = clock()
        key = self.cv.waitKey(self.delay)
        self.wait_ms = (clock()-t)*1000
        return key


def run(cv, Camera, Detector):
    try:
        with Camera() as cam:
            for code, delay in (("G01",15),("G02",1),("G02",15),("G01",1)):
                label, cue = POSES[code]
                header = [f"Right hand | {label} | {delay} ms preview wait",cue]
                while True:
                    key = show(cv,cam.read().image,header+["Hold pose, SPACE to start. Q quits."])
                    if key == "quit":
                        return
                    if key == " ":
                        break
                ui = TimedUI(cv,delay)
                times, ticks, previews = [], [], []
                valid = 0
                with Detector() as detector:
                    while True:
                        t0 = clock()
                        frame = cam.read()
                        t1 = clock()
                        tick = frame.timestamp_ms
                        elapsed = tick-ticks[0] if ticks else 0
                        if elapsed >= 2000:
                            break
                        ticks.append(tick)
                        image = frame.image
                        hands, _ = detector.detect(image,tick)
                        t2 = clock()
                        row = measure(hands,"Right",image.shape[1],image.shape[0],elapsed)
                        t3 = clock()
                        valid += row["status"] == "ok"
                        if elapsed >= len(previews)*650 and len(previews)<3:
                            previews.append(image.copy())
                        key = show(ui,image,header+[f"Recording {elapsed/1000:.1f} / 2 s",
                                                  row["status"], "Q quit"])
                        t4 = clock()
                        times.append([(t1-t0)*1000,(t2-t1)*1000,(t3-t2)*1000,
                                      (t4-t3)*1000-ui.wait_ms,ui.wait_ms,(t4-t0)*1000])
                        if key == "quit":
                            return
                summarize(code,delay,ticks,times,valid)
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    import cv2
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    run(cv2,Camera,HandDetector)
