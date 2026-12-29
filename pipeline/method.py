"""
Joint winner x method-of-victory model.

Six outcomes: A by KO, A by submission, A by decision, and B's three. That is
exactly what the prop market prices, so the model's output is directly
comparable to -- and directly bettable against -- those prices.

SYMMETRY is enforced the same way as the winner model, but with a twist: which
corner is "A" is arbitrary, so mirroring a row must flip the features AND
permute the label (A-by-KO becomes B-by-KO). Predictions average the forward
and mirrored views with the same permutation, which makes the output exactly
invariant to corner assignment.

Odds are never inputs here either. They appear only in the evaluation.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import xgboost as xgb

import train as T

HERE = os.path.dirname(__file__)
CLEAN = os.path.join(HERE, "..", "data", "clean")

CLASSES = ["a_ko", "a_sub", "a_dec", "b_ko", "b_sub", "b_dec"]
SWAP = np.array([3, 4, 5, 0, 1, 2])          # label permutation under a corner swap

PARAMS = dict(max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6,
              min_child_weight=60, reg_lambda=10.0, reg_alpha=1.0, gamma=0.5)


def load(min_year: int = 2010) -> pd.DataFrame:
    """Feature table plus the 6-class label."""
    X = pd.read_csv(f"{CLEAN}/features.csv", parse_dates=["date"])
    fights = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"])
    X = X.merge(fights[["fight_id", "method"]], on="fight_id", how="left")
    X = X[X.winner.isin(["a", "b"]) & X.method.isin(["KO", "SUB", "DEC_U", "DEC_S", "DEC_M"])]
    meth = np.select([X.method.eq("KO"), X.method.eq("SUB")], [0, 1], default=2)
    X = X.copy()
    X["mlab"] = np.where(X.winner.eq("a"), meth, meth + 3)
    X["y"] = (X.winner == "a").astype(int)          # kept so T.mirror works
    X = X[X.date.dt.year >= min_year].sort_values("date").reset_index(drop=True)
    return X


def mirror(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    m = T.mirror(df, feats)
    m["mlab"] = SWAP[df["mlab"].values]
    return m


def fit(tr, va, feats, params=None, seed=7, n_estimators=2500):
    p = dict(PARAMS if params is None else params)
    trm = pd.concat([tr, mirror(tr, feats)], ignore_index=True)
    vam = pd.concat([va, mirror(va, feats)], ignore_index=True)
    m = xgb.XGBClassifier(n_estimators=n_estimators, objective="multi:softprob",
                          num_class=6, eval_metric="mlogloss",
                          early_stopping_rounds=100, tree_method="hist",
                          random_state=seed, **p)
    m.fit(trm[feats], trm.mlab, eval_set=[(vam[feats], vam.mlab)], verbose=False)
    return m


def predict(model, df: pd.DataFrame, feats: list[str], temp: float = 1.0) -> np.ndarray:
    """Symmetrised 6-class probabilities."""
    fwd = model.predict_proba(df[feats])
    rev = model.predict_proba(T.mirror(df, feats)[feats])[:, SWAP]
    p = (fwd + rev) / 2.0
    if temp != 1.0:
        p = np.clip(p, 1e-9, 1.0) ** temp
        p = p / p.sum(axis=1, keepdims=True)
    return p / p.sum(axis=1, keepdims=True)


def tune_temperature(p: np.ndarray, y: np.ndarray) -> float:
    """One scalar sharpening/softening parameter, chosen on validation."""
    best = (np.inf, 1.0)
    for t in np.arange(0.6, 1.65, 0.05):
        q = np.clip(p, 1e-9, 1.0) ** t
        q = q / q.sum(axis=1, keepdims=True)
        ll = log_loss(y, q, labels=list(range(6)))
        if ll < best[0]:
            best = (ll, float(t))
    return best[1]


def walk_forward(X, feats, start_year=2015) -> pd.DataFrame:
    """Retrain each January; predict the fights that follow."""
    out = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        m = fit(tr, va, feats)
        t = tune_temperature(predict(m, va, feats), va.mlab.values)
        p = predict(m, te, feats, temp=t)
        d = pd.DataFrame(p, columns=CLASSES)
        d["fight_id"] = te.fight_id.values
        d["date"] = te.date.values
        d["year"] = yr
        d["mlab"] = te.mlab.values
        out.append(d)
        print(f"  {yr}: trained on {len(tr)} -> {len(te)} fights, "
              f"mlogloss {log_loss(te.mlab, p, labels=list(range(6))):.4f}  T={t:.2f}")
    return pd.concat(out, ignore_index=True)
