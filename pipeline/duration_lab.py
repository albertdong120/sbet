"""
Measured trial-and-error for the duration model. One experiment at a time,
walk-forward only, results appended to api/reports/duration_lab.csv.

Validation-set tuning is how v2.3 fooled itself: 25 configs against one split
moved validation 0.0075 and walk-forward 0.0006. Everything here is scored on
walk-forward predictions the model never saw, and the headline comparison is
always against the market on the odds-covered slice.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np, pandas as pd
import duration as D, duration_train as T, duration_features as F

REPORTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api", "reports")
LOG = os.path.join(REPORTS, "duration_lab.csv")


def prep(min_year=2005, groups=("shape", "matchup", "divrate", "rounds")):
    d = D.load(min_year=min_year)
    if groups:
        d, _ = F.add(d, groups=groups)
    d = d.copy()
    return d, D.feature_cols(d)


def evaluate(d, cols, target="dist", params=None, seeds=(0,), label="", note="", **kw):
    mo = pd.read_csv(os.path.join(os.path.dirname(LOG), "..", "..", "data",
                                  "clean", "method_odds.csv"))
    mkt = mo.assign(mkt_dec=mo.mkt_a_dec + mo.mkt_b_dec)[["fight_id", "mkt_dec"]]
    dm = d[["fight_id", "year", target]].merge(mkt, on="fight_id", how="left")

    oofs = []
    t0 = time.time()
    for s in seeds:
        oof, _ = T.walkforward(d, cols, target, params=params, seed=s, **kw)
        oofs.append(oof)
    oof = np.nanmean(np.vstack(oofs), axis=0)
    ok = ~np.isnan(oof)
    y = d[target].values.astype(float)
    full = D.summary(oof[ok], y[ok], label)

    cov = ok & dm.mkt_dec.notna().values & (d.year.values >= 2015) & (d.year.values <= 2024)
    sub = D.summary(oof[cov], y[cov], label + " (odds slice)")
    mk = D.summary(dm.mkt_dec.values[cov], y[cov], "market")

    row = dict(label=label, note=note, target=target, n_feat=len(cols),
               n=full["n"], ll=full["ll"], auc=full["auc"], brier=full["brier"],
               ece=full["ece"], sharp=full["sharp"],
               n_cov=sub["n"], ll_cov=sub["ll"], auc_cov=sub["auc"],
               ll_mkt=mk["ll"], auc_mkt=mk["auc"],
               gap_ll=sub["ll"]-mk["ll"], gap_auc=mk["auc"]-sub["auc"],
               seeds=len(seeds), secs=round(time.time()-t0, 1))
    print(f"{label:<34} ll {full['ll']:.4f}  auc {full['auc']:.4f}  "
          f"| vs mkt  ll {sub['ll']:.4f}/{mk['ll']:.4f}  auc {sub['auc']:.4f}/{mk['auc']:.4f}"
          f"  ({row['secs']}s)", flush=True)
    hdr = not os.path.exists(LOG)
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=hdr, index=False)
    return row, oof
