"""Serialize confirmed messages away from the capture loop."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from threading import Lock


class Speaker:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.last = 0
        self.generation = 0
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None
        self.failed = False

    def submit(self, event_id, text):
        if event_id <= self.last:
            return False
        self.last = event_id
        if not self.enabled:
            return False
        self.pool.submit(self._play, self.generation, text)
        return True

    def _play(self, generation, text):
        try:
            with self.lock:
                if generation != self.generation:
                    return
                child = subprocess.Popen(
                    [sys.executable, "-m", "palmvector.sapi"],
                    stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.current = child
            try:
                _, err = child.communicate(text.encode("utf-8"), timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate()
                raise RuntimeError("Speech timed out")
            if child.returncode:
                raise RuntimeError(err.decode(errors="replace").strip() or "Voice exited")
            with self.lock:
                if generation == self.generation:
                    self.failed = False
        except Exception as exc:
            with self.lock:
                if generation == self.generation:
                    self.failed = True
                    print("Voice unavailable. Text is still active.", exc, flush=True)
        finally:
            with self.lock:
                self.current = None

    def toggle(self):
        with self.lock:
            self.enabled = not self.enabled
            if not self.enabled:
                self.generation += 1
                if self.current is not None and self.current.poll() is None:
                    try:
                        self.current.terminate()
                    except OSError:
                        pass

    def close(self):
        if self.enabled:
            self.toggle()
        self.pool.shutdown(wait=True, cancel_futures=True)
