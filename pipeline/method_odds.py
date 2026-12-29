"""
Join method-of-victory prop odds (KO / submission / decision, per fighter).

These are a SEPARATE market from the moneyline and a much thinner one -- the
raw overround across the six prices averages 19.9%, versus 3.5% on the
moneyline. Thin markets are where a model has the best chance of finding
something, and also where the price you pay to be right is highest.

As with the moneyline, odds are a scoreboard, never a model input.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
RAW = os.path.join(HERE, "..", "data", "raw")
CLEAN = os.path.join(HERE, "..", "data", "clean")

COLS = ["date", "R_fighter", "B_fighter",
        "r_ko_odds", "b_ko_odds", "r_sub_odds", "b_sub_odds",
        "r_dec_odds", "b_dec_odds"]

# class order used everywhere: A by KO, A by SUB, A by DEC, then B's three
CLASSES = ["a_ko", "a_sub", "a_dec", "b_ko", "b_sub", "b_dec"]


def implied(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))


def _norm(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.strip().str.lower()
             .str.replace(r"[^a-z ]", "", regex=True)
             .str.replace(r"\s+", " ", regex=True))


def build() -> pd.DataFrame:
    o = pd.read_csv(f"{RAW}/ufc-master.csv", low_memory=False)[COLS].copy()
    o["date"] = pd.to_datetime(o.date, errors="coerce")
    o = o.dropna()
    o["kr"], o["kb"] = _norm(o.R_fighter), _norm(o.B_fighter)

    fights = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"])
    fr = pd.read_csv(f"{CLEAN}/fighters.csv")
    nm = dict(zip(fr.fighter_id, fr.name))
    f = fights[["fight_id", "date", "fighter_a", "fighter_b"]].copy()
    f["ka"], f["kb2"] = _norm(f.fighter_a.map(nm)), _norm(f.fighter_b.map(nm))

    out = []
    for how in ("fwd", "rev"):
        left, right = (["date", "ka", "kb2"], ["date", "kr", "kb"]) if how == "fwd" \
            else (["date", "ka", "kb2"], ["date", "kb", "kr"])
        j = f.merge(o, left_on=left, right_on=right, how="inner")
        if j.empty:
            continue
        # in the reversed match our fighter_a is the file's B fighter
        pa = ("r", "b") if how == "fwd" else ("b", "r")
        raw = np.column_stack([
            implied(j[f"{pa[0]}_ko_odds"]), implied(j[f"{pa[0]}_sub_odds"]),
            implied(j[f"{pa[0]}_dec_odds"]), implied(j[f"{pa[1]}_ko_odds"]),
            implied(j[f"{pa[1]}_sub_odds"]), implied(j[f"{pa[1]}_dec_odds"])])
        tot = raw.sum(axis=1, keepdims=True)
        dev = raw / tot
        d = pd.DataFrame(dev, columns=[f"mkt_{c}" for c in CLASSES])
        d["fight_id"] = j.fight_id.values
        d["method_overround"] = (tot.ravel() - 1.0)
        for i, c in enumerate(CLASSES):
            d[f"odds_{c}"] = j[[f"{pa[0]}_ko_odds", f"{pa[0]}_sub_odds",
                                f"{pa[0]}_dec_odds", f"{pa[1]}_ko_odds",
                                f"{pa[1]}_sub_odds", f"{pa[1]}_dec_odds"]].iloc[:, i].values
        out.append(d)

    res = pd.concat(out, ignore_index=True).drop_duplicates("fight_id")
    os.makedirs(CLEAN, exist_ok=True)
    res.to_csv(f"{CLEAN}/method_odds.csv", index=False)
    return res


if __name__ == "__main__":
    r = build()
    print(f"method odds joined for {len(r):,} fights")
    print(f"  mean overround across the six prices: {r.method_overround.mean()*100:.1f}%")
    print(f"  (the moneyline's is about 3.5% -- this market is far thinner)")
