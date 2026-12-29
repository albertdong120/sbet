"""
Walk-forward predictions carrying EVERY feature column, for both models.

One run of this feeds the whole per-feature screen. The alternative -- refit
per feature -- is 116 walk-forwards to answer questions that need none, and it
would take a day to say what this says in four minutes.

usage:
  python3 audit_wf.py winner [seed]     -> wf_audit_winner[_sN].csv
  python3 audit_wf.py method [seed]     -> wf_audit_method[_sN].csv
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def winner(seed=7, start_year=2018):
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    X = T.load(2010)
    feats = [f for f in rep["features"] if f in X.columns]
    print(f"winner: {len(X)} fights, {len(feats)} features, seed {seed}")
    out = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = F.fit_stack(tr, va, feats, rep["params"], seed=seed)
        p = F.stack_predict(S, te)
        d = te[["fight_id", "date"] + feats].copy()
        d["year"], d["y"], d["p"] = yr, te.y.values, p
        out.append(d)
        print(f"  {yr}: n={len(te)} ll={log_loss(te.y, np.clip(p,1e-6,1-1e-6)):.4f}",
              flush=True)
    return pd.concat(out, ignore_index=True), feats


def method(seed=7, start_year=2015):
    import method as M
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    X = M.load(2010)
    feats = [f for f in meta["features"] if f in X.columns]
    print(f"method: {len(X)} fights, {len(feats)} features, seed {seed}")
    out = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        m = M.fit(tr, va, feats, seed=seed)
        t = M.tune_temperature(M.predict(m, va, feats), va.mlab.values)
        p = M.predict(m, te, feats, temp=t)
        d = te[["fight_id", "date"] + feats].copy()
        d["year"], d["mlab"], d["y"] = yr, te.mlab.values, te.y.values
        for i, c in enumerate(M.CLASSES):
            d[c] = p[:, i]
        out.append(d)
        print(f"  {yr}: n={len(te)} mll="
              f"{log_loss(te.mlab, p, labels=list(range(6))):.4f} T={t:.2f}", flush=True)
    return pd.concat(out, ignore_index=True), feats


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "winner"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    sfx = "" if seed == 7 else f"_s{seed}"
    W, feats = (winner(seed) if which == "winner" else method(seed))
    path = os.path.join(CLEAN, f"wf_audit_{which}{sfx}.csv")
    W.to_csv(path, index=False)
    print(f"wrote {path}  ({len(W)} fights, {len(feats)} features)")
