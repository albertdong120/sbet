"""
Final duration model + honest report.

    python pipeline/duration_final.py

Config chosen by ~45 walk-forward experiments (api/reports/duration_lab.csv):
  training pool   fights from 2010 (2006/2000/1994 all scored worse -- the sport
                  changed; an expanding window from 2010 beat every rolling
                  window and every recency-weighting half-life)
  features        the existing stack + shape/matchup/round groups from
                  duration_features.py, deduplicated, + moneyline mismatch
  ensemble        3 seeds of a binary classifier on `dist` and 3 seeds of an
                  AFT survival model on time-to-finish, right-censored at the
                  horn, isotonically calibrated walk-forward, averaged
  scoring         walk-forward only; every prediction is for a year the model
                  was not trained on

Hyperparameter tuning was measured and did nothing: 18 configs spanned 0.0019
of log loss, inside seed noise. So did feature selection and monotonic
constraints. The ceiling here is information, not fitting.

Writes api/reports/duration_report.json and api/models/duration_*.json.
"""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.isotonic import IsotonicRegression
import duration as D, duration_train as T, duration_features as F

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
REPORTS = os.path.join(HERE, "..", "api", "reports")
MODELS = os.path.join(HERE, "..", "api", "models")

MIN_YEAR = 2010
GROUPS = ("shape", "matchup", "rounds")
SEEDS = (0, 1, 2)
# exact duplicates found by the audit; keep the older name, drop the newer
DEDUPE = ["pace_mismatch", "ko_pressure", "sub_pressure", "extra_rounds", "max_minutes"]


def build():
    d, _ = F.add(D.load(min_year=MIN_YEAR), groups=GROUPS)
    d = d.copy()
    od = pd.read_csv(f"{CLEAN}/odds.csv")
    pm = d[["fight_id"]].merge(od[["fight_id", "p_market_a"]], on="fight_id", how="left").p_market_a.values
    d["ml_mismatch"] = np.abs(pm - 0.5)
    d["ml_fav"] = np.maximum(pm, 1 - pm)
    d["ml_missing"] = np.isnan(pm).astype(float)
    d["ml_mismatch_x_rounds"] = d.ml_mismatch.values * d.sched_rounds.values
    cols = [c for c in D.feature_cols(d) if c not in DEDUPE]
    return d, cols


def calibrate_wf(raw, y, yr, first=2014):
    out = np.full(len(raw), np.nan)
    for ty in range(first, int(yr.max()) + 1):
        tr = (yr < ty) & ~np.isnan(raw); te = (yr == ty) & ~np.isnan(raw)
        if te.sum() == 0 or tr.sum() < 400:
            continue
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98)
        ir.fit(raw[tr], y[tr]); out[te] = ir.predict(raw[te])
    return out


def main():
    d, cols = build()
    y = d.dist.values.astype(float); yr = d.year.values
    print(f"rows {len(d):,}  features {len(cols)}  pool from {MIN_YEAR}")

    bins = [T.walkforward(d, cols, "dist", seed=s)[0] for s in SEEDS]
    afts = [calibrate_wf(T.aft_walkforward(d, cols, dist="extreme", seed=s), y, yr) for s in SEEDS]
    model = np.nanmean(np.vstack(bins + afts), axis=0)
    bucket = T.multi_walkforward(d, cols, "bucket", 5)

    mo = pd.read_csv(f"{CLEAN}/method_odds.csv")
    mo["mkt_dec"] = mo.mkt_a_dec + mo.mkt_b_dec
    mkt = d[["fight_id"]].merge(mo[["fight_id", "mkt_dec"]], on="fight_id", how="left").mkt_dec.values
    ok = ~np.isnan(model)
    cov = ok & np.isfinite(mkt) & (yr >= 2015) & (yr <= 2024)

    rep = {"config": dict(min_year=MIN_YEAR, groups=list(GROUPS), seeds=list(SEEDS),
                          n_features=len(cols), n_rows=int(len(d))),
           "walkforward": {}, "vs_market": {}}
    for nm, m in (("all_years", ok), ("odds_slice_2015_2024", cov)):
        rep["walkforward"][nm] = D.summary(model[m], y[m], nm)
    rep["vs_market"]["model"] = D.summary(model[cov], y[cov], "model")
    rep["vs_market"]["market"] = D.summary(mkt[cov], y[cov], "market")
    rep["vs_market"]["base_rate"] = D.summary(np.full(cov.sum(), y[cov].mean()), y[cov], "base")

    # ordinal quality of the round distribution
    bok = ~np.isnan(bucket[:, 0])
    yb = d.bucket.values[bok]
    Pb = bucket[bok]
    base_b = np.tile(np.bincount(yb, minlength=5)/len(yb), (len(yb), 1))
    rep["round_distribution"] = dict(
        rps=D.rps(Pb, yb), rps_base=D.rps(base_b, yb),
        mlogloss=D.logloss_multi(Pb, yb), mlogloss_base=D.logloss_multi(base_b, yb),
        n=int(bok.sum()))

    # derived markets straight off the bucket distribution
    for tgt, idx in (("over_25", [3, 4]), ("dist", [4])):
        p = Pb[:, idx].sum(axis=1) if len(idx) > 1 else Pb[:, idx[0]]
        rep["walkforward"][f"derived_{tgt}"] = D.summary(p, d[tgt].values[bok], tgt)

    os.makedirs(REPORTS, exist_ok=True)
    pd.DataFrame({"fight_id": d.fight_id, "date": d.date, "year": yr, "y_dist": y,
                  "p_model": model, "p_market": mkt,
                  **{f"p_bucket_{i}": bucket[:, i] for i in range(5)}}
                 ).to_csv(f"{REPORTS}/duration_walkforward.csv", index=False)

    # ship a model trained on everything, for serving
    os.makedirs(MODELS, exist_ok=True)
    dtr = xgb.DMatrix(d[cols].values.astype(np.float32), label=y, feature_names=cols)
    nb = int(np.mean([T.walkforward(d, cols, "dist", seed=0)[1].mean()])) or 300
    bst = xgb.train(dict(T.BASE, seed=0), dtr, nb)
    bst.save_model(f"{MODELS}/duration_xgb.json")
    json.dump({"features": cols, "min_year": MIN_YEAR, "n_rounds": nb},
              open(f"{MODELS}/duration_meta.json", "w"), indent=1)

    json.dump(rep, open(f"{REPORTS}/duration_report.json", "w"), indent=1, default=float)
    print(json.dumps(rep["vs_market"], indent=1, default=lambda x: round(float(x), 4)))
    print(json.dumps(rep["round_distribution"], indent=1, default=lambda x: round(float(x), 4)))
    print("wrote api/reports/duration_report.json")


if __name__ == "__main__":
    main()
