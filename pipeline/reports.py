"""
Regenerate the explanation reports the API serves, for the CURRENT model.

  perm_importance_val.csv   per-feature permutation importance
  group_ablation.csv        what breaks when a whole family is removed
  feature_audit.csv         coverage / degeneracy / direction per feature
  reliability.csv           the walk-forward reliability curve

These were previously produced by hand at various times, so api/reports could
end up describing a feature set the shipped model no longer had -- an ablation
table for 90 features sitting beside a 55-feature model. This module rebuilds
all of them from the artifacts that are actually deployed, and refresh.py calls
it, so they cannot drift apart again.

Column names are the ones api/model.py reads: `n` and `val_logloss` for the
ablation table, `delta_logloss` and `sd` for importance.
"""
from __future__ import annotations
import json, os, shutil, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import train as T
import ablate as A

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
REPORTS = os.path.join(HERE, "..", "api", "reports")

COPY = ["reliability.csv", "walkforward.csv", "odds.csv", "feature_audit.csv",
        "perm_importance_val.csv", "group_ablation.csv"]


def deployed():
    cfg = json.load(open(os.path.join(MODELS, "linear.json")))
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    return list(cfg["features"]), rep.get("params", {})


def main():
    feats, params = deployed()
    X = T.load(2010)
    tr, va, te = T.chrono_split(X)
    print(f"rebuilding reports for the deployed {len(feats)}-feature model")

    m = A.fit_xgb(tr, va, feats, params)
    pi = A.permutation_importance(m, va, feats, n_rep=8)
    pi.to_csv(f"{CLEAN}/perm_importance_val.csv", index=False)
    print(f"  permutation importance: top 5 = "
          f"{', '.join(pi.feature.head(5))}")

    g = A.group_ablation(tr, va, te, feats, params)
    g = g[g.dropped != "(nothing)"].rename(columns={"n_feats": "n",
                                                    "log_loss": "val_logloss"})
    g[["dropped", "n", "val_logloss", "damage"]].to_csv(
        f"{CLEAN}/group_ablation.csv", index=False)
    print("  group ablation:")
    print(g[["dropped", "n", "damage"]].round(5).to_string(index=False))

    os.makedirs(REPORTS, exist_ok=True)
    for f in COPY:
        src = os.path.join(CLEAN, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(REPORTS, f))
    print(f"\ncopied {len(COPY)} report files into api/reports")


if __name__ == "__main__":
    main()
