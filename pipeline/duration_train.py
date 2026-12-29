"""
Walk-forward trainer for the duration model.

For each test year, train on every fight that happened before it. That is the
only honest way to score this: any split that lets the model see the future
inflates every number. Early stopping uses the last slice of the training
window, never the test year.
"""
from __future__ import annotations
import numpy as np, pandas as pd, xgboost as xgb
import duration as D

BASE = dict(objective="binary:logistic", eval_metric="logloss",
            max_depth=4, eta=0.03, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=40, reg_lambda=2.0, nthread=8)
FIRST_TEST_YEAR = 2013


def walkforward(d, cols, target, params=None, num_round=3000, seed=0,
                first_year=FIRST_TEST_YEAR, monotone=None, verbose=False,
                window=None, halflife=None):
    p = dict(BASE); p.update(params or {}); p["seed"] = seed
    if monotone is not None:
        p["monotone_constraints"] = "(" + ",".join(str(int(m)) for m in monotone) + ")"
    y = d[target].values.astype(float)
    Xall = d[cols].values.astype(np.float32)
    years = d.year.values
    oof = np.full(len(d), np.nan)
    rounds = []
    for ty in range(first_year, int(years.max())+1):
        tr = years < ty
        if window:
            tr = tr & (years >= ty - window)
        te = years == ty
        if te.sum() == 0 or tr.sum() < 500:
            continue
        idx = np.where(tr)[0]
        cut = int(len(idx)*0.85)
        fit, val = idx[:cut], idx[cut:]
        wt = None
        if halflife:
            wt = 0.5 ** ((ty - years[fit]) / float(halflife))
        dtr = xgb.DMatrix(Xall[fit], label=y[fit], weight=wt, feature_names=cols)
        dva = xgb.DMatrix(Xall[val], label=y[val], feature_names=cols)
        bst = xgb.train(p, dtr, num_round, evals=[(dva, "val")],
                        early_stopping_rounds=80, verbose_eval=False)
        rounds.append(bst.best_iteration)
        dte = xgb.DMatrix(Xall[te], feature_names=cols)
        oof[te] = bst.predict(dte, iteration_range=(0, bst.best_iteration+1))
        if verbose:
            print(f"    {ty}  n={te.sum():4d}  rounds={bst.best_iteration}")
    return oof, np.array(rounds)


def multi_walkforward(d, cols, target, nclass, params=None, num_round=3000, seed=0,
                      first_year=FIRST_TEST_YEAR):
    p = dict(BASE); p.update(params or {})
    p.update(objective="multi:softprob", eval_metric="mlogloss",
             num_class=nclass, seed=seed)
    y = d[target].values.astype(int)
    Xall = d[cols].values.astype(np.float32)
    years = d.year.values
    oof = np.full((len(d), nclass), np.nan)
    for ty in range(first_year, int(years.max())+1):
        tr, te = years < ty, years == ty
        if te.sum() == 0 or tr.sum() < 500:
            continue
        idx = np.where(tr)[0]; cut = int(len(idx)*0.85)
        fit, val = idx[:cut], idx[cut:]
        dtr = xgb.DMatrix(Xall[fit], label=y[fit], feature_names=cols)
        dva = xgb.DMatrix(Xall[val], label=y[val], feature_names=cols)
        bst = xgb.train(p, dtr, num_round, evals=[(dva, "val")],
                        early_stopping_rounds=80, verbose_eval=False)
        oof[te] = bst.predict(xgb.DMatrix(Xall[te], feature_names=cols),
                              iteration_range=(0, bst.best_iteration+1))
    return oof


def scored(d, oof, target, mask=None):
    m = ~np.isnan(oof) if mask is None else (~np.isnan(oof)) & mask
    return D.summary(oof[m], d[target].values[m]), m


def aft_walkforward(d, cols, params=None, num_round=3000, seed=0,
                    first_year=FIRST_TEST_YEAR, dist="logistic"):
    """
    Time-to-finish survival, right-censored at the final horn.

    The binary `dist` target throws away everything about WHEN a finish landed:
    a 0:30 knockout and a 14:50 knockout are the same row. Treating a decision
    as "the finish would have come later than 900s" and a finish as an exact
    time uses that information, and P(goes the distance) falls out as S(horn).
    """
    import scipy.stats as st
    p = dict(objective="survival:aft", eval_metric="aft-nloglik",
             aft_loss_distribution=dist, aft_loss_distribution_scale=1.0,
             max_depth=BASE["max_depth"], eta=BASE["eta"],
             subsample=BASE["subsample"], colsample_bytree=BASE["colsample_bytree"],
             min_child_weight=BASE["min_child_weight"], nthread=8, seed=seed)
    p.update(params or {})
    secs = d.fight_secs.values.astype(float)
    horn = d.sched_rounds.values.astype(float) * 300.0
    censored = d.dist.values.astype(bool)
    lo = np.where(censored, horn, secs)
    hi = np.where(censored, np.inf, secs)
    Xall = d[cols].values.astype(np.float32)
    years = d.year.values
    out = np.full(len(d), np.nan)
    for ty in range(first_year, int(years.max())+1):
        tr, te = years < ty, years == ty
        if te.sum() == 0 or tr.sum() < 500:
            continue
        idx = np.where(tr)[0]; cut = int(len(idx)*0.85)
        fit, val = idx[:cut], idx[cut:]
        def dm(ix):
            m = xgb.DMatrix(Xall[ix], feature_names=cols)
            m.set_float_info("label_lower_bound", lo[ix])
            m.set_float_info("label_upper_bound", hi[ix])
            return m
        bst = xgb.train(p, dm(fit), num_round, evals=[(dm(val), "val")],
                        early_stopping_rounds=80, verbose_eval=False)
        mu = np.log(np.clip(bst.predict(xgb.DMatrix(Xall[te], feature_names=cols),
                                        iteration_range=(0, bst.best_iteration+1)), 1e-6, None))
        sigma = float(p.get("aft_loss_distribution_scale", 1.0))
        z = (np.log(horn[te]) - mu) / sigma
        surv = 1.0 - (st.logistic.cdf(z) if dist == "logistic" else
                      st.norm.cdf(z) if dist == "normal" else st.gumbel_r.cdf(z))
        out[te] = surv
    return out
