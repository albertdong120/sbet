"""
Duration model -- shared data layer.

Targets, splits and metrics for every "how long does it last" question:
went the distance, over 1.5 / 2.5 rounds, round bucket, method.

Odds are a scoreboard, never an input. Nothing in-fight is ever a feature.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
REPORTS = os.path.join(HERE, "..", "api", "reports")

CUT_15, CUT_25, CUT_45 = 7*60+30, 12*60+30, 22*60+30
EPS = 1e-12

# never features: identifiers, outcomes, anything that leaks the result
DROP = {"fight_id", "date", "fighter_a", "fighter_b", "winner", "division",
        "promotion", "event_id", "event_name", "location", "method",
        "end_round", "end_time_secs", "fight_secs", "sched_rounds_y",
        "is_finish", "went_distance", "is_draw", "is_nc", "referee",
        "details", "bonuses", "had_bonus", "div_limit", "is_title",
        "is_catchweight_y", "is_openweight", "is_womens_y", "div_ordinal_y",
        "year_y", "dist", "over_15", "over_25", "over_45", "bucket",
        "method3", "is_ko", "is_sub", "is_dec"}


def load(min_year=2005):
    X = pd.read_csv(f"{CLEAN}/features.csv", parse_dates=["date"], low_memory=False)
    f = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"], low_memory=False)
    keep = ["fight_id", "method", "end_round", "end_time_secs", "fight_secs",
            "sched_rounds", "is_finish", "went_distance", "is_nc", "is_draw", "referee"]
    d = X.merge(f[keep], on="fight_id", how="inner", suffixes=("", "_y"))
    d = d[~d.is_nc.astype(bool)]
    d = d.dropna(subset=["fight_secs", "sched_rounds", "method"])
    d["year"] = d.date.dt.year
    d = d[d.year >= min_year].sort_values("date").reset_index(drop=True)

    m = d.method.astype(str).str.upper()
    d["is_dec"] = m.str.contains("DEC").astype(int)
    d["is_sub"] = m.str.contains("SUB").astype(int)
    d["is_ko"] = ((~m.str.contains("DEC")) & (~m.str.contains("SUB"))).astype(int)
    d["method3"] = np.where(d.is_ko == 1, 0, np.where(d.is_sub == 1, 1, 2))

    d["dist"] = d.went_distance.astype(int)
    d["over_15"] = (d.fight_secs > CUT_15).astype(int)
    d["over_25"] = (d.fight_secs > CUT_25).astype(int)
    d["over_45"] = (d.fight_secs > CUT_45).astype(int)
    # bucket: 0=R1, 1=R2, 2=R3, 3=R4/R5, 4=decision
    b = np.where(d.dist == 1, 4, np.clip(d.end_round.values - 1, 0, 3).astype(int))
    d["bucket"] = b
    return d


def feature_cols(d):
    cols = []
    for c in d.columns:
        if c in DROP or c.endswith("_y"):
            continue
        if not np.issubdtype(d[c].dtype, np.number):
            continue
        cols.append(c)
    return cols


# ---------------------------------------------------------------- metrics
def logloss(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1-EPS); y = np.asarray(y, float)
    return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))

def brier(p, y):
    return float(np.mean((np.asarray(p, float)-np.asarray(y, float))**2))

def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    r = pd.Series(p).rank().values; n1 = y.sum(); n0 = len(y)-n1
    if n1 == 0 or n0 == 0: return float("nan")
    return float((r[y == 1].sum() - n1*(n1+1)/2)/(n1*n0))

def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    qs = np.quantile(p, np.linspace(0, 1, bins+1)); qs[0], qs[-1] = -np.inf, np.inf
    tot = 0.0
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (p > lo) & (p <= hi)
        if m.sum(): tot += m.sum()/len(p)*abs(p[m].mean()-y[m].mean())
    return float(tot)

def sharp(p):
    return float(np.mean(np.abs(np.asarray(p, float)-0.5)))

def rps(P, y_idx):
    """Ranked probability score -- the right metric for an ordinal outcome."""
    P = np.asarray(P, float); n, k = P.shape
    Y = np.zeros_like(P); Y[np.arange(n), y_idx] = 1.0
    return float(np.mean(np.sum((np.cumsum(P, 1) - np.cumsum(Y, 1))**2, axis=1))/(k-1))

def logloss_multi(P, y_idx):
    P = np.clip(np.asarray(P, float), EPS, None); P = P/P.sum(1, keepdims=True)
    return float(-np.mean(np.log(P[np.arange(len(y_idx)), y_idx])))


def summary(p, y, label=""):
    return dict(label=label, n=len(y), ll=logloss(p, y), brier=brier(p, y),
                auc=auc(p, y), ece=ece(p, y), sharp=sharp(p))


def fmt(s):
    return (f"  {s['label']:<32} ll {s['ll']:.4f}  auc {s['auc']:.4f}  "
            f"brier {s['brier']:.4f}  ece {s['ece']:.4f}  sharp {s['sharp']:.3f}")
