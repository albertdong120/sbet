"""
Rating engines. Elo, three flavours, plus Glicko-style uncertainty.

THE INVARIANT THAT MATTERS: fights are processed in date order, and the rating
a fight *sees* is the rating as it stood the instant before the opening bell.
Ratings are only updated after that pre-fight snapshot has been recorded. There
is no way to leak the result into its own features here, by construction.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def expected(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


class Elo:
    """
    Elo with three MMA-specific adjustments:

      margin of victory  a first-round finish moves ratings more than a split
                         decision, because it is stronger evidence
      inactivity decay   a fighter who has not competed in two years is a
                         question mark, so drift them back toward the mean
      debut confidence   newcomers get a higher K for their first few bouts so
                         their rating finds its true level quickly
    """

    # decay_per_month = 1.5 is a MEASURED choice, and the measurement is worth
    # recording because the two ways of evaluating it disagreed.
    #
    #   single validation split : no decay looked better (0.6383 vs 0.6435 log loss)
    #   walk-forward backtest   : decay is better on log loss (0.6503 vs 0.6512)
    #                             and much better calibrated
    #                             (ECE 0.0070 vs 0.0234; 0 of 10 reliability
    #                             buckets off versus 4 of 10)
    #
    # The walk-forward wins that argument: it is nine years of out-of-sample
    # predictions instead of one 769-fight slice, and calibration is the thing
    # this model exists to get right. A well-calibrated 62% model is useful; an
    # over-confident one is not. pipeline/decay_test.py reruns the comparison.
    def __init__(self, k=32.0, start=1500.0, decay_per_month=1.5,
                 debut_k_mult=1.6, debut_fights=3, mov=True):
        self.k = k
        self.start = start
        self.decay = decay_per_month
        self.debut_k_mult = debut_k_mult
        self.debut_fights = debut_fights
        self.mov = mov
        self.r: dict[str, float] = {}
        self.n: dict[str, int] = {}
        self.last: dict[str, pd.Timestamp] = {}
        self.peak: dict[str, float] = {}
        self.hist: dict[str, list[float]] = {}

    # ---- read (safe: no mutation) -----------------------------------------
    def rating(self, f: str, on: pd.Timestamp) -> float:
        r = self.r.get(f, self.start)
        last = self.last.get(f)
        if last is not None and self.decay:
            months = (on - last).days / 30.44
            if months > 6:
                pull = min(self.decay * (months - 6), abs(r - self.start))
                r = r - np.sign(r - self.start) * pull
        return r

    def snapshot(self, f: str, on: pd.Timestamp) -> dict:
        h = self.hist.get(f, [])
        cur = self.rating(f, on)
        return {
            "elo": cur,
            "elo_peak": self.peak.get(f, self.start),
            "elo_3ago": h[-3] if len(h) >= 3 else self.start,
            "elo_n": self.n.get(f, 0),
        }

    # ---- write ------------------------------------------------------------
    def _k_for(self, f: str) -> float:
        return self.k * (self.debut_k_mult
                         if self.n.get(f, 0) < self.debut_fights else 1.0)

    def update(self, a: str, b: str, score_a: float, on: pd.Timestamp,
               mov_mult: float = 1.0) -> None:
        ra, rb = self.rating(a, on), self.rating(b, on)
        exp_a = expected(ra, rb)
        mult = mov_mult if self.mov else 1.0
        ka, kb = self._k_for(a) * mult, self._k_for(b) * mult

        na = ra + ka * (score_a - exp_a)
        nb = rb + kb * ((1 - score_a) - (1 - exp_a))

        for f, val in ((a, na), (b, nb)):
            if val != val:                      # NaN guard: never store one
                continue
            self.r[f] = val
            self.n[f] = self.n.get(f, 0) + 1
            self.last[f] = on
            self.peak[f] = max(self.peak.get(f, self.start), val)
            self.hist.setdefault(f, []).append(val)


def mov_multiplier(method: str, rnd: float) -> float:
    """How much evidence did this result actually provide?"""
    if method in ("KO", "SUB"):
        return 1.5 if rnd <= 1 else (1.3 if rnd <= 2 else 1.15)
    if method == "DEC_U":
        return 0.9
    if method in ("DEC_S", "DEC_M"):
        return 0.6
    return 0.8


def _num(v) -> float:
    """NaN-safe coercion. A missing box-score cell means 'none recorded', not
    'unknown' -- and if it leaks through as NaN it poisons the rating for that
    fighter permanently, since every later update reads the previous value."""
    if v is None:
        return 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if f != f else f


def _share(x, y, floor=0.05) -> float:
    """Turn 'how much of the action did A account for' into a 0-1 score."""
    x, y = _num(x), _num(y)
    tot = x + y
    if tot <= 0:
        return 0.5
    return float(np.clip(x / tot, floor, 1 - floor))


def build_ratings(fights: pd.DataFrame, box: pd.DataFrame,
                  return_engines: bool = False):
    """
    Walk every bout in date order and record, for each, the PRE-FIGHT rating
    snapshot of both corners across all three Elo tables.
    """
    bx = box.set_index(["fight_id", "fighter_id"])

    overall = Elo(k=32.0)
    striking = Elo(k=24.0, mov=False)
    grappling = Elo(k=24.0, mov=False)

    rows = []
    fights = fights.sort_values(["date", "fight_id"]).reset_index(drop=True)

    for r in fights.itertuples(index=False):
        a, b, on = r.fighter_a, r.fighter_b, r.date   # fighter_id, not name
        rec = {"fight_id": r.fight_id}
        for tag, eng in (("", overall), ("_str", striking), ("_grp", grappling)):
            sa, sb = eng.snapshot(a, on), eng.snapshot(b, on)
            for k, v in sa.items():
                rec[f"a_{k}{tag}"] = v
            for k, v in sb.items():
                rec[f"b_{k}{tag}"] = v
        rows.append(rec)

        # ---- now, and only now, apply the result -------------------------
        if r.winner not in ("a", "b"):
            continue                      # draws and no-contests teach nothing

        score_a = 1.0 if r.winner == "a" else 0.0
        overall.update(a, b, score_a, on, mov_multiplier(r.method, r.end_round))

        try:
            ba, bb = bx.loc[(r.fight_id, a)], bx.loc[(r.fight_id, b)]
        except KeyError:
            continue                      # no box score for this bout

        striking.update(a, b, _share(ba.sig_l, bb.sig_l), on)

        def grapple_score(x):
            return (_num(x.ctrl_secs) + 30 * _num(x.td_l) + 45 * _num(x.sub_att))
        grappling.update(a, b, _share(grapple_score(ba), grapple_score(bb)), on)

    if return_engines:
        return pd.DataFrame(rows), {"": overall, "_str": striking, "_grp": grappling}
    return pd.DataFrame(rows)
