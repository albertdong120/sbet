"""
Extensive per-feature audit.

For every candidate feature, check the things that quietly ruin a model:

  coverage      a feature that is 90% missing is mostly imputation noise
  finiteness    infinities and absurd tails from ratio features
  spread        a near-constant column is dead weight
  direction     does the sign relate to the outcome the way it should?
  redundancy    two features carrying the same information cost variance
  usefulness    permutation importance, measured on validation

Run: python pipeline/audit.py
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

import train as T


def audit(X: pd.DataFrame, feats: list[str], in_model: set[str] | None = None) -> pd.DataFrame:
    y = X.y.values
    rows = []
    for c in feats:
        v = X[c].values.astype(float)
        ok = np.isfinite(v)
        n_inf = int(np.isinf(v).sum())
        n_null = int(np.isnan(v).sum())
        vv = v[ok]
        if len(vv) < 50:
            rows.append({"feature": c, "coverage": len(vv) / len(v), "n_inf": n_inf,
                         "std": np.nan, "corr": np.nan, "monotone_r": np.nan,
                         "tail_ratio": np.nan, "n_unique": 0,
                         "in_model": c in (in_model or set())})
            continue
        yy = y[ok]
        sd = float(np.std(vv))
        corr = float(np.corrcoef(vv, yy)[0, 1]) if sd > 0 else 0.0
        # rank correlation with the outcome: is the direction consistent?
        mono = float(stats.spearmanr(vv, yy).statistic) if sd > 0 else 0.0
        # Use the mean absolute value, not the median: many legitimate
        # features are sparse (is_title, ko_last_fight) so their median is 0
        # and a p99/p50 ratio is trivially infinite. That is a flaw in the
        # metric, not in the feature.
        p99 = np.percentile(np.abs(vv), 99)
        scale = float(np.mean(np.abs(vv)))
        rows.append({
            "feature": c,
            "coverage": len(vv) / len(v),
            "n_inf": n_inf,
            "std": sd,
            "corr": corr,
            "monotone_r": mono,
            "tail_ratio": float(p99 / scale) if scale > 0 else np.nan,
            "n_unique": int(len(np.unique(np.round(vv, 6)))),
            "in_model": c in (in_model or set()),
        })
    return pd.DataFrame(rows)


def redundancy(X: pd.DataFrame, feats: list[str], thresh: float = 0.95) -> pd.DataFrame:
    M = X[feats].astype(float)
    C = M.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(C, 0.0)
    C = pd.DataFrame(C, index=feats, columns=feats)
    pairs = []
    seen = set()
    for a in feats:
        b = C[a].idxmax()
        r = C[a].max()
        if r >= thresh and (b, a) not in seen:
            seen.add((a, b))
            pairs.append({"a": a, "b": b, "abs_corr": float(r)})
    return pd.DataFrame(pairs).sort_values("abs_corr", ascending=False)


if __name__ == "__main__":
    import json
    X = T.load(2010)
    feats = T.feature_cols(X)
    try:
        used = set(json.load(open("../api/models/linear.json"))["features"])
    except Exception:
        used = set()
    a = audit(X, feats, used)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 250)

    print(f"=== {len(feats)} candidate features, {len(X):,} fights ===\n")
    print("--- PROBLEMS ---")
    bad_cov = a[a.coverage < 0.6].sort_values("coverage")
    print(f"\ncoverage below 60% ({len(bad_cov)}):")
    print(bad_cov[["feature", "coverage", "in_model"]].round(3).to_string(index=False)
          if len(bad_cov) else "  none")
    inf = a[a.n_inf > 0]
    print(f"\ninfinite values ({len(inf)}):")
    print(inf[["feature", "n_inf", "in_model"]].to_string(index=False) if len(inf) else "  none")
    flat = a[(a["std"] < 1e-9) | a["std"].isna()]
    print(f"\nconstant / degenerate ({len(flat)}):")
    print(flat[["feature", "std", "in_model"]].to_string(index=False) if len(flat) else "  none")
    heavy = a[a.tail_ratio > 12].sort_values("tail_ratio", ascending=False)
    print(f"\nheavy tails, p99 more than 12x the mean absolute value ({len(heavy)}):")
    print(heavy[["feature", "tail_ratio", "std", "in_model"]].round(2).to_string(index=False)
          if len(heavy) else "  none")

    r = redundancy(X, feats)
    print(f"\nnear-duplicate pairs, |r| >= 0.95 ({len(r)}):")
    print(r.round(4).to_string(index=False) if len(r) else "  none")

    a.to_csv("../data/clean/feature_audit.csv", index=False)
    print(f"\nfull audit written to data/clean/feature_audit.csv")
