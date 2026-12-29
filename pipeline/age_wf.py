"""
Step 1 of the age audit: walk-forward out-of-sample predictions, keeping the
age columns alongside each prediction.

Identical protocol to final.walk_forward -- retrain each January on everything
before the previous July, validate on the second half of the previous year,
predict the year that follows -- so the predictions are the same ones the
README's headline numbers are scored on.

usage: python3 age_wf.py [out.csv] [seed]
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

KEEP = ["age_diff", "age_max", "elo_diff", "elo_peak_diff", "elo_trend_diff",
        "listed_lbs_diff", "reach_diff", "height_diff", "n_fights_diff",
        "career_mins_diff", "win_pct_diff", "div_ordinal", "sched_rounds",
        "layoff_days_diff", "ko_losses_3y_diff", "damage_taken_diff"]


def walk_forward_keep(X, feats, params, start_year=2018, seed=7):
    out = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = F.fit_stack(tr, va, feats, params, seed=seed)
        p = F.stack_predict(S, te)
        d = pd.DataFrame({"fight_id": te.fight_id.values, "date": te.date.values,
                          "year": yr, "y": te.y.values, "p": p})
        for c in KEEP:
            if c in te.columns:
                d[c] = te[c].values
        out.append(d)
        print(f"  {yr}: n={len(te)} ll={log_loss(te.y, np.clip(p,1e-6,1-1e-6)):.4f} "
              f"acc={((p>=.5).astype(int)==te.y.values).mean():.4f}", flush=True)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CLEAN, "wf_preds_agetest.csv")
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    X = T.load(2010)
    feats = [f for f in rep["features"] if f in X.columns]
    print(f"loaded {len(X)} fights, {len(feats)} deployed features, seed {seed}")
    print("age family in the deployed set:",
          [f for f in feats if f.startswith("age_") or "youth" in f])
    W = walk_forward_keep(X, feats, rep["params"], seed=seed)
    W.to_csv(out, index=False)
    print(f"wrote {out}  ({len(W)} fights)")
