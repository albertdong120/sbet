"""
Join historical betting odds onto the fight table.

CRITICAL: only the odds columns are taken from this file. It also carries
`R_avg_SIG_STR_landed`-style career-average columns, and those averages
INCLUDE the fight in their own row -- the classic leak. They are dropped on
sight and never reach the model.

Odds are used as a SCOREBOARD, never as a training feature. The pure model has
to form its own opinion; the market's opinion is what we grade it against, and
what tells us whether a disagreement is worth betting.

De-vigging: raw implied probabilities sum to ~1.035 because the book's margin
is baked in. Normalising so they sum to 1 recovers the market's actual opinion.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
RAW = os.path.join(HERE, "..", "data", "raw")
CLEAN = os.path.join(HERE, "..", "data", "clean")

KEEP = ["date", "R_fighter", "B_fighter", "R_odds", "B_odds"]


def implied(american: np.ndarray) -> np.ndarray:
    a = np.asarray(american, dtype=float)
    return np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))


def _norm(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.strip().str.lower()
             .str.replace(r"[^a-z ]", "", regex=True)
             .str.replace(r"\s+", " ", regex=True))


def build() -> pd.DataFrame:
    o = pd.read_csv(f"{RAW}/ufc-master.csv", low_memory=False)[KEEP].copy()
    o["date"] = pd.to_datetime(o.date, errors="coerce")
    o = o.dropna(subset=["date", "R_odds", "B_odds"])

    pr, pb = implied(o.R_odds.values), implied(o.B_odds.values)
    tot = pr + pb
    o["p_r"] = pr / tot
    o["overround"] = tot - 1.0
    o["kr"] = _norm(o.R_fighter)
    o["kb"] = _norm(o.B_fighter)

    fights = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"])
    fighters = pd.read_csv(f"{CLEAN}/fighters.csv")
    nm = dict(zip(fighters.fighter_id, fighters.name))
    f = fights[["fight_id", "date", "fighter_a", "fighter_b"]].copy()
    f["ka"] = _norm(f.fighter_a.map(nm))
    f["kb2"] = _norm(f.fighter_b.map(nm))

    # match on the same day, either corner ordering
    fwd = f.merge(o, left_on=["date", "ka", "kb2"], right_on=["date", "kr", "kb"],
                  how="inner")
    fwd["p_market_a"] = fwd.p_r
    fwd["odds_a"], fwd["odds_b"] = fwd.R_odds, fwd.B_odds

    rev = f.merge(o, left_on=["date", "ka", "kb2"], right_on=["date", "kb", "kr"],
                  how="inner")
    rev["p_market_a"] = 1.0 - rev.p_r
    rev["odds_a"], rev["odds_b"] = rev.B_odds, rev.R_odds

    out = (pd.concat([fwd, rev], ignore_index=True)
             .drop_duplicates("fight_id")
             [["fight_id", "p_market_a", "odds_a", "odds_b", "overround"]])
    os.makedirs(CLEAN, exist_ok=True)
    out.to_csv(f"{CLEAN}/odds.csv", index=False)
    return out


if __name__ == "__main__":
    out = build()
    fights = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"])
    recent = fights[fights.date >= "2010-01-01"]
    print(f"matched odds for {len(out):,} fights")
    print(f"  coverage of 2010+ bouts: {len(out)/len(recent)*100:.1f}%  ({len(recent):,} total)")
    print(f"  mean overround (vig): {out.overround.mean()*100:.2f}%")
