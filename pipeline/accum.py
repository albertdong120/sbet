"""
Time-aware accumulators.

Three ideas that the first version of this model got wrong, all in one place.

RECENCY WEIGHTING
    A career average treats a fight from 2015 exactly like one from 2026.
    Fighters change -- they improve, they decline, they change camps. Every
    accumulator here decays exponentially with a configurable half-life, so
    recent evidence dominates without older evidence being thrown away.

SHRINKAGE
    A fighter with two UFC bouts has an extremely noisy strike rate, and the
    old model trusted it exactly as much as a twenty-fight sample. Rates are
    shrunk toward a league prior with a pseudo-count worth roughly one fight of
    exposure, so small samples pull toward average instead of toward whatever
    happened to occur.

OPPONENT ADJUSTMENT
    Landing five significant strikes a minute against journeymen is not the
    same accomplishment as landing five against contenders, and the old model
    could not tell the difference. `Rel` tracks what a fighter actually did
    against what an average fighter would have been expected to do against
    those specific opponents -- the same idea as OPS+ or adjusted plus-minus.
    A value of 1.0 is exactly league average; 1.3 means 30% better than the
    opposition typically allows.
"""
from __future__ import annotations
import math


class EW:
    """Exponentially-weighted ratio accumulator: numerator over exposure."""

    __slots__ = ("hl", "num", "den", "last")

    def __init__(self, halflife_days: float = 900.0):
        self.hl = float(halflife_days)
        self.num = 0.0
        self.den = 0.0
        self.last = None

    def _weight(self, on) -> float:
        if self.last is None:
            return 1.0
        dt = (on - self.last).days
        return 0.5 ** (max(dt, 0) / self.hl) if self.hl > 0 else 1.0

    @staticmethod
    def _f(v) -> float:
        """NaN-safe. `float(v or 0)` is not: NaN is truthy and passes straight
        through, and a single NaN poisons the accumulator forever after."""
        if v is None:
            return 0.0
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if f != f else f

    def add(self, on, num: float, den: float) -> None:
        w = self._weight(on)
        self.num = self.num * w + self._f(num)
        self.den = self.den * w + self._f(den)
        self.last = on

    def rate(self, on, prior: float, k: float):
        """Shrunk, decayed rate. `k` is prior strength in exposure units."""
        if self.last is None:
            return None
        w = self._weight(on)
        n, d = self.num * w, self.den * w
        tot = d + k
        if tot <= 0:
            return None
        out = (n + k * prior) / tot
        return None if out != out else out

    def exposure(self, on) -> float:
        return self.den * self._weight(on) if self.last is not None else 0.0


class Rel:
    """
    Opponent-adjusted performance index.

    `add(date, actual, expected)` where `expected` is what an average fighter
    would have produced against that opponent, given the same exposure. The
    reported value is actual/expected, decayed and shrunk toward 1.0.
    """

    __slots__ = ("ew",)

    def __init__(self, halflife_days: float = 900.0):
        self.ew = EW(halflife_days)

    def add(self, on, actual: float, expected: float) -> None:
        self.ew.add(on, actual, expected)

    def value(self, on, k: float = 20.0):
        return self.ew.rate(on, prior=1.0, k=k)
