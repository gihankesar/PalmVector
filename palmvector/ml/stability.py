"""Causal filters over final gesture codes. Times are milliseconds."""
from collections import Counter, deque
from math import exp

METHODS = ("raw", "vote5", "ema100", "hold120")
PENDING = "Pending"


class Filters:
    def __init__(self):
        self.last = None
        self.side = None
        self.window = deque(maxlen=5)
        self.weights = {}
        self.candidate = self.confirmed = None
        self.since = None

    def update(self, t, side, code):
        if code in ("Unknown", "Unavailable"):
            self.__init__()
            return dict.fromkeys(METHODS, code)
        if self.last is not None and (side != self.side or not 0 < t-self.last <= 200):
            self.__init__()
        dt = 0 if self.last is None else t-self.last
        self.last, self.side = t, side
        self.window.append(code)
        winner, count = Counter(self.window).most_common(1)[0]
        vote = winner if count >= 3 else PENDING

        # Exponential average of one-hot final labels, not shape probabilities.
        decay = exp(-dt/100) if self.weights else 0
        for k in self.weights:
            self.weights[k] *= decay
        self.weights[code] = self.weights.get(code, 0) + 1-decay
        ema = max(self.weights, key=self.weights.get)

        if self.candidate != code:
            self.candidate, self.since = code, t
        if t-self.since >= 120:
            self.confirmed = code
        return dict(zip(METHODS, (code, vote, ema, self.confirmed or PENDING)))
