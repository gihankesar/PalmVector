"""One local message per deliberate hold, then wait for hand removal."""
from palmvector.ml.stability import Filters


class MessageGate:
    def __init__(self, messages, hold_ms=600, release_ms=400):
        self.messages = messages
        self.hold_ms = hold_ms
        self.release_ms = release_ms
        self.filters = Filters()
        self.locked = False
        self.last = self.absent = self.candidate = None
        self.progress = 0
        self.display = "Unavailable"

    def update(self, tick, side, raw, reason):
        """Return a code once. Only consecutive no-hand readings unlock."""
        if self.last is not None and not 0 < tick - self.last <= 200:
            self.absent = self.candidate = None
        self.last = tick
        valid = reason == "ok" and side in ("Left", "Right") and raw in self.messages
        code = raw if valid or raw == "Unknown" else "Unavailable"
        self.display = self.filters.update(tick, side, code)["vote5"]
        self.progress = 0
        if self.locked:
            if reason != "missing":
                self.absent = None
            elif self.absent is None:
                self.absent = tick
            elif tick - self.absent >= self.release_ms:
                self.locked = False
                self.absent = None
            return None
        if not valid or self.display != raw:
            self.candidate = None
            return None
        if self.candidate != (side, raw):
            self.candidate = side, raw
            self.since = tick
        self.progress = min(1, (tick - self.since) / self.hold_ms)
        if self.progress == 1:
            self.locked = True
            self.candidate = None
            return raw
        return None
