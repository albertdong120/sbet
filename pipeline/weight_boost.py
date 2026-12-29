"""
The direct intervention: give the weight features more influence and see what
happens out of sample. XGBoost's feature_weights biases per-tree column
sampling toward the named columns, so a multiplier of 10 means the trees see
the weight features roughly ten times as often as any other column. If weight
really is under-used, this should help. Walk-forward, so nothing is in sample.

usage: python3 weight_boost.py <multiplier> [seed ...]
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
RESULT = "/tmp/weight_boost_results.json"
WEIGHT_FEATS = {"listed_lbs_diff", "est_fight_night_lbs_diff", "frame_index_sum",
                "div_move_a", "div_move_b", "div_exp_diff", "div_ordinal"}

rep = json.load(open(os.path.join(HERE, "..", "api", "models", "report.json")))
X = T.load(2010)
feats = [f for f in rep["features"] if f in X.columns]
params = rep["params"]
mult = float(sys.argv[1])
seeds = [int(a) for a in sys.argv[2:]] or [7, 13]

fw = np.ones(len(feats))
for i, f in enumerate(feats):
    if f in WEIGHT_FEATS:
        fw[i] = mult

def fit_xgb(tr, va, fs, ps, seed=7):
    trm = pd.concat([tr, T.mirror(tr, fs)], ignore_index=True)
    vam = pd.concat([va, T.mirror(va, fs)], ignore_index=True)
    m = xgb.XGBClassifier(n_estimators=4000, objective="binary:logistic",
                          eval_metric="logloss", early_stopping_rounds=120,
                          tree_method="hist", random_state=seed,
                          monotone_constraints=T.monotone_str(fs),
                          feature_weights=fw, **ps)
    m.fit(trm[fs], trm["y"], eval_set=[(vam[fs], vam["y"])], verbose=False)
    return m
A.fit_xgb = fit_xgb

def wf(seed):
    out = []
    for yr in range(2018, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60: continue
        S = F.fit_stack(tr, va, feats, params, seed=seed)
        out.append(pd.DataFrame({"fight_id": te.fight_id.values, "y": te.y.values,
                                 "p": F.stack_predict(S, te),
                                 "lbs": te.listed_lbs_diff.values}))
    return pd.concat(out, ignore_index=True)

res = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
for sd in seeds:
    P = wf(sd)
    y = np.r_[P.y.values, 1 - P.y.values]
    p = np.r_[P.p.values, 1 - P.p.values]
    lbs = np.r_[P.lbs.values, -P.lbs.values]
    big = np.abs(lbs) >= 20
    flip = lbs < 0
    ll = log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))
    acc = ((p >= .5).astype(int) == y).mean()
    heavier_pred = np.where(flip[big], 1 - p[big], p[big]).mean()
    res.setdefault(str(mult), {})[str(sd)] = dict(
        ll=float(ll), acc=float(acc), heavier_pred_20lb=float(heavier_pred))
    print(f"mult {mult} seed {sd}: ll {ll:.5f} acc {acc*100:.2f}% "
          f"pred-on-heavier(>=20lb) {heavier_pred*100:.1f}%", flush=True)
json.dump(res, open(RESULT, "w"), indent=1)
