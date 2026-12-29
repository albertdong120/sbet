"""
The direct intervention for the age audit.

Two things a residual analysis cannot settle:

  SENSITIVITY  hold a real fight fixed and sweep the age gap. How many points
               of win probability does the model actually move? Same sweep for
               Elo, so the two sit on one scale.

  RETRAIN      change how much influence the age features get and re-run the
               whole walk-forward. XGBoost's feature_weights biases per-tree
               column sampling, so a multiplier of 0.25 means the trees see
               age roughly a quarter as often as any other column; "drop"
               removes them outright. If age is over-weighted, turning it down
               should IMPROVE out-of-sample log loss. Several seeds, because
               the effect being argued about is smaller than seed noise for a
               single run.

usage: python3 age_boost.py [sens|boost|both]
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "api", "models")
CLEAN = os.path.join(HERE, "..", "data", "clean")
AGE_FEATS = {"age_diff", "age_max"}
RESULT = "/tmp/age_boost_results.json"

rep = json.load(open(os.path.join(MODELS, "report.json")))
X = T.load(2010)
FEATS = [f for f in rep["features"] if f in X.columns]
PARAMS = rep["params"]

_orig_fit_xgb = A.fit_xgb


def make_fit(feature_weights):
    def fit_xgb(tr, va, fs, ps, seed=7):
        trm = pd.concat([tr, T.mirror(tr, fs)], ignore_index=True)
        vam = pd.concat([va, T.mirror(va, fs)], ignore_index=True)
        kw = {}
        if feature_weights is not None:
            kw["feature_weights"] = feature_weights
        m = xgb.XGBClassifier(n_estimators=4000, objective="binary:logistic",
                              eval_metric="logloss", early_stopping_rounds=120,
                              tree_method="hist", random_state=seed,
                              monotone_constraints=T.monotone_str(fs),
                              **kw, **ps)
        m.fit(trm[fs], trm["y"], eval_set=[(vam[fs], vam["y"])], verbose=False)
        return m
    return fit_xgb


def walk_forward(feats, seed, start_year=2018):
    rows = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = F.fit_stack(tr, va, feats, PARAMS, seed=seed)
        p = F.stack_predict(S, te)
        rows.append(pd.DataFrame({"y": te.y.values, "p": p, "year": yr}))
    d = pd.concat(rows, ignore_index=True)
    # both corners, which is how the README scores everything
    y = np.concatenate([d.y.values, 1 - d.y.values])
    p = np.concatenate([d.p.values, 1 - d.p.values])
    return (float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))),
            float(((p >= .5).astype(int) == y).mean()), len(d))


# --------------------------------------------------------------- sensitivity
def sensitivity(seed=7):
    print("\n=== how far does the model actually move on age vs Elo? ===")
    tr, va, te = T.chrono_split(X)
    A.fit_xgb = _orig_fit_xgb
    S = F.fit_stack(tr, va, FEATS, PARAMS, seed=seed)
    base = F.stack_predict(S, te)
    print(f"    holdout n={len(te)}, mean p={base.mean():.4f}")
    for col, grid, unit in (("age_diff", np.arange(-12, 13, 3), "years"),
                            ("elo_diff", np.arange(-300, 301, 75), "Elo"),
                            ("listed_lbs_diff", np.arange(-30, 31, 10), "lb")):
        if col not in FEATS:
            print(f"  {col}: not in the model"); continue
        print(f"\n  -- sweeping {col} ({unit}), everything else held fixed")
        prev = None
        for v in grid:
            d = te.copy(); d[col] = float(v)
            if col == "age_diff" and "age_max" in d.columns:
                pass          # age_max held fixed on purpose: this isolates the GAP
            p = F.stack_predict(S, d)
            delta = "" if prev is None else f"  ({p.mean()-prev:+.4f})"
            print(f"     {col} = {v:>6.0f}: mean p = {p.mean():.4f}{delta}")
            prev = p.mean()
        lo = F.stack_predict(S, te.assign(**{col: float(grid[0])})).mean()
        hi = F.stack_predict(S, te.assign(**{col: float(grid[-1])})).mean()
        print(f"     TOTAL SWING across the sweep: {abs(hi-lo)*100:.2f} pts")


# ------------------------------------------------------------------ retrain
def boost(seeds=(7, 13), mults=(0.1, 0.25, 1.0, 4.0), do_drop=True):
    res = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
    configs = [(f"mult_{m}", m) for m in mults] + ([("drop", None)] if do_drop else [])
    for name, m in configs:
        for seed in seeds:
            key = f"{name}|{seed}"
            if key in res:
                continue
            if name == "drop":
                feats = [f for f in FEATS if f not in AGE_FEATS]
                A.fit_xgb = make_fit(None)
            else:
                feats = FEATS
                fw = np.ones(len(feats))
                for i, f in enumerate(feats):
                    if f in AGE_FEATS:
                        fw[i] = m
                A.fit_xgb = make_fit(fw)
            ll, acc, n = walk_forward(feats, seed)
            res[key] = {"ll": ll, "acc": acc, "n": n}
            json.dump(res, open(RESULT, "w"), indent=1)
            print(f"  {key:14s} ll={ll:.5f} acc={acc:.4f} n={n}", flush=True)
    A.fit_xgb = _orig_fit_xgb

    print("\n=== walk-forward log loss by age influence (both corners) ===")
    agg = {}
    for k, v in res.items():
        nm = k.split("|")[0]
        agg.setdefault(nm, []).append(v["ll"])
    ctrl = np.mean(agg.get("mult_1.0", [np.nan]))
    order = sorted(agg, key=lambda n: (n == "drop", float(n.split("_")[1]) if "_" in n else 9e9))
    print(f"    {'config':12s} {'mean ll':>9s} {'vs control':>11s}  {'seeds':>6s}   spread")
    for nm in order:
        v = np.array(agg[nm])
        print(f"    {nm:12s} {v.mean():9.5f} {v.mean()-ctrl:+11.5f}  {len(v):6d}   "
              f"{v.min():.5f}-{v.max():.5f}")
    print("\n    down-weighting age should HELP if age is over-weighted.")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("sens", "both"):
        sensitivity()
    if what in ("boost", "both"):
        boost()
