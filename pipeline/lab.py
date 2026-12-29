"""
Experiment harness. Every idea gets measured the same way, or the comparison
is worthless.

Protocol:
  * fit on train, score on validation -- the TEST set is never touched here
  * the same hyperparameters for every arm unless the arm IS a hyperparameter
  * repeat over several seeds and report mean +/- sd, because a single-seed
    difference of 0.002 log loss on ~900 validation fights is noise

Anything that does not beat the baseline by more than the seed noise gets
thrown away, no matter how good the idea sounded.
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import xgboost as xgb

import train as T

BASE_PARAMS = dict(max_depth=4, learning_rate=0.02, subsample=0.8,
                   colsample_bytree=0.6, min_child_weight=40,
                   reg_lambda=10.0, reg_alpha=2.0, gamma=0.0)


def fit_predict(tr, va, feats, params=None, seed=7, sample_weight=None,
                monotone=None, n_estimators=4000):
    p = dict(BASE_PARAMS if params is None else params)
    trm = pd.concat([tr, T.mirror(tr, feats)], ignore_index=True)
    vam = pd.concat([va, T.mirror(va, feats)], ignore_index=True)
    w = None
    if sample_weight is not None:
        w = np.concatenate([sample_weight, sample_weight])
    kw = {}
    if monotone is not None:
        kw["monotone_constraints"] = "(" + ",".join(str(monotone.get(c, 0)) for c in feats) + ")"
    m = xgb.XGBClassifier(n_estimators=n_estimators, objective="binary:logistic",
                          eval_metric="logloss", early_stopping_rounds=120,
                          tree_method="hist", random_state=seed, **p, **kw)
    m.fit(trm[feats], trm["y"], sample_weight=w,
          eval_set=[(vam[feats], vam["y"])], verbose=False)
    return m


def score(tr, va, feats, seeds=(7, 17, 27), **kw) -> tuple[float, float]:
    """Mean and sd of validation log loss across seeds."""
    out = []
    for s in seeds:
        m = fit_predict(tr, va, feats, seed=s, **kw)
        p = T.symmetric_predict(m, va, feats)
        out.append(log_loss(va.y, np.clip(p, 1e-6, 1 - 1e-6)))
    return float(np.mean(out)), float(np.std(out))


def score_bagged(tr, va, feats, seeds=(7, 17, 27, 37, 47), **kw) -> float:
    """Average the PREDICTIONS across seeds, rather than the scores."""
    ps = []
    for s in seeds:
        m = fit_predict(tr, va, feats, seed=s, **kw)
        ps.append(T.symmetric_predict(m, va, feats))
    p = np.mean(ps, axis=0)
    return float(log_loss(va.y, np.clip(p, 1e-6, 1 - 1e-6)))


def report(name: str, mean: float, sd: float, base: float, base_sd: float) -> str:
    d = mean - base
    noise = max(base_sd, sd, 1e-9)
    verdict = "BETTER" if d < -noise else ("worse" if d > noise else "noise")
    return f"  {name:38s} {mean:.5f} +/-{sd:.5f}   {d:+.5f}   {verdict}"
