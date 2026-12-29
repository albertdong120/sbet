"""
Final model: fit, calibrate, evaluate, and persist everything the API needs.

Also runs a WALK-FORWARD BACKTEST, which is the number to actually believe.
A single train/test split gives you one sample of one era. Walk-forward
retrains at the start of every year and predicts the fights that follow, which
is exactly how the model gets used in production -- and it produces hundreds of
genuinely out-of-sample predictions instead of one lucky or unlucky slice.
"""
from __future__ import annotations
import json, os, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import xgboost as xgb

warnings.filterwarnings("ignore")
import train as T
import ablate as A

OUT = os.path.join(os.path.dirname(__file__), "..", "api", "models")
CLEAN = os.path.join(os.path.dirname(__file__), "..", "data", "clean")
MIN_YEAR = 2010
VERSION = "2.6.0"   # 2.6: archive top-up; shipped models refitted on every fight


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_stack(tr, va, feats, params, seed=7):
    """XGB + logistic, blended on validation, then Platt-calibrated."""
    xm = A.fit_xgb(tr, va, feats, params, seed=seed)
    lr, _ = T.baseline_logreg(tr, va, feats)          # fit on tr, scored on va
    pv_x = T.symmetric_predict(xm, va, feats)
    pv_l = T.symmetric_predict(lr, va, feats)

    best_w, best_ll = 0.5, np.inf
    for w in np.arange(0, 1.001, 0.05):
        ll = log_loss(va.y, np.clip(w * pv_x + (1 - w) * pv_l, 1e-6, 1 - 1e-6))
        if ll < best_ll:
            best_ll, best_w = ll, float(w)

    pv = best_w * pv_x + (1 - best_w) * pv_l

    # Platt calibration, fitted WITHOUT an intercept and on the mirrored
    # validation set.
    #
    # Why this matters: which fighter is "A" is an arbitrary labelling choice,
    # so the calibration map has to obey  f(-x) = 1 - f(x).  For a logistic
    # link that is true if and only if the intercept is zero. Fit it the normal
    # way and the calibrator quietly bakes in the validation set's corner base
    # rate, and P(A beats B) + P(B beats A) comes out at 1.08 instead of 1.
    # Mirroring makes the data symmetric; fit_intercept=False makes the
    # constraint exact rather than approximate.
    lv = _logit(pv)
    cal = LogisticRegression(fit_intercept=False).fit(
        np.concatenate([lv, -lv]).reshape(-1, 1),
        np.concatenate([va.y.values, 1 - va.y.values]))
    return dict(xgb=xm, lr=lr, w=best_w, cal=cal, feats=feats)


def refit_all(S, X, params, seed=7):
    """The model that ships: the validated recipe, refitted on every fight.

    Selection, tuning, blending and calibration all need held-out fights, so
    `S` is fitted on fights before VAL_START only. Shipping that object -- as
    this file used to -- means the served model never learns from anything
    recent, however often refresh.py runs. So keep everything validation chose
    (features, params, tree count, blend weight, Platt slope) and spend all the
    data on the fit itself.

    This object is NOT scored: it has seen every fight. The walk-forward is
    what measures the recipe.
    """
    n_trees = int(S["xgb"].best_iteration) + 1
    feats = S["feats"]
    Xm = pd.concat([X, T.mirror(X, feats)], ignore_index=True)
    m = xgb.XGBClassifier(n_estimators=n_trees, objective="binary:logistic",
                          eval_metric="logloss", tree_method="hist", random_state=seed,
                          monotone_constraints=T.monotone_str(feats), **params)
    m.fit(Xm[feats], Xm["y"], verbose=False)
    lr, _ = T.baseline_logreg(X, X.head(1), feats)
    return dict(S, xgb=m, lr=lr)


def stack_predict(S, df):
    px = T.symmetric_predict(S["xgb"], df, S["feats"])
    pl = T.symmetric_predict(S["lr"], df, S["feats"])
    p = S["w"] * px + (1 - S["w"]) * pl
    return S["cal"].predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def search(tr, va, feats, n=60, seed=7):
    rng = np.random.default_rng(seed)
    # min_child_weight range shifted upward: the trials showed 80 clearly beats
    # 20-40 on this sample size, and 160 is too much.
    grid = dict(max_depth=[3, 4, 5], learning_rate=[0.01, 0.02, 0.03],
                subsample=[0.6, 0.7, 0.8, 0.9], colsample_bytree=[0.4, 0.5, 0.6, 0.8],
                min_child_weight=[60, 80, 100, 120], reg_lambda=[1.0, 3.0, 10.0, 30.0],
                reg_alpha=[0.0, 0.5, 2.0], gamma=[0.0, 0.5, 2.0])
    best = (np.inf, None)
    for _ in range(n):
        p = {k: rng.choice(v).item() for k, v in grid.items()}
        m = A.fit_xgb(tr, va, feats, p, seed=seed)
        ll = log_loss(va.y, np.clip(T.symmetric_predict(m, va, feats), 1e-6, 1 - 1e-6))
        if ll < best[0]:
            best = (ll, p)
    return best[1], best[0]


def walk_forward(X, feats, params, start_year=2018):
    """Retrain each January; predict every fight that year. Fully out of sample."""
    preds = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = fit_stack(tr, va, feats, params)
        p = stack_predict(S, te)
        preds.append(pd.DataFrame({"fight_id": te.fight_id.values, "date": te.date.values,
                                   "year": yr, "y": te.y.values, "p": p,
                                   "elo_diff": te.elo_diff.values,
                                   "division": te.division.values}))
        print(f"  {yr}: trained on {len(tr)} -> {len(te)} fights, "
              f"logloss {log_loss(te.y, np.clip(p,1e-6,1-1e-6)):.4f} "
              f"acc {((p>=.5).astype(int)==te.y.values).mean():.4f}")
    return pd.concat(preds, ignore_index=True)


def both_corners(y, p):
    """Score every fight in BOTH corner orderings.

    Which fighter the archive lists first is an accident of scraping, and in
    this data the first-listed fighter wins 56.8% of the time. The model is
    corner-blind by construction, so it predicts ~50% on average -- and scored
    against that 56.8% base rate it looks badly under-confident. Reliability
    then reports the DATASET's corner bias as if it were the model's error:
    expected calibration error 0.0436 scored one way, 0.0075 scored both ways,
    for identical predictions.

    Since P(B beats A) = 1 - P(A beats B) exactly (see symcheck.py), the
    mirrored half needs no second model call: flip the label and the
    probability. This is the honest denominator, because the product never asks
    "does the red corner win" -- it asks about two named fighters in an
    arbitrary order.
    """
    y = np.asarray(y, float); p = np.asarray(p, float)
    return np.concatenate([y, 1.0 - y]), np.concatenate([p, 1.0 - p])


def reliability(y, p, bins=10):
    y = np.asarray(y, float); p = np.asarray(p, float)
    q = pd.qcut(pd.Series(p), bins, duplicates="drop", labels=False).to_numpy()
    d = pd.DataFrame({"y": y, "p": p, "q": q})
    g = d.groupby("q").agg(n=("y", "size"), predicted=("p", "mean"),
                           observed=("y", "mean"), lo=("p", "min"), hi=("p", "max"))
    # Wilson interval, so "off the line" can be judged against sample size
    z = 1.96
    n, ph = g.n.values, g.observed.values
    den = 1 + z**2 / n
    ctr = (ph + z**2 / (2*n)) / den
    half = z * np.sqrt(ph*(1-ph)/n + z**2/(4*n**2)) / den
    g["ci_lo"] = np.clip(ctr - half, 0, 1)
    g["ci_hi"] = np.clip(ctr + half, 0, 1)
    return g.reset_index(drop=True)


if __name__ == "__main__":
    X = T.load(MIN_YEAR)
    tr, va, te = T.chrono_split(X)
    all_feats = T.feature_cols(X)
    print("ranking features on validation ...")
    seed_params, _ = search(tr, va, all_feats, n=25)
    seed_model = A.fit_xgb(tr, va, all_feats, seed_params)
    pi = A.permutation_importance(seed_model, va, all_feats, n_rep=8)
    pi.to_csv(f"{CLEAN}/perm_importance_val.csv", index=False)
    order = pi.feature.tolist()
    best_k, best_ll = len(all_feats), np.inf
    for k in (35, 45, 55, 65, 75, 90, len(all_feats)):
        m = A.fit_xgb(tr, va, order[:k], seed_params)
        ll = log_loss(va.y, np.clip(T.symmetric_predict(m, va, order[:k]), 1e-6, 1 - 1e-6))
        print(f"  k={k:3d}  val logloss {ll:.5f}")
        if ll < best_ll:
            best_ll, best_k = ll, k
    feats = order[:best_k]
    print(f"  keeping {best_k} of {len(all_feats)}")
    print(f"features {len(feats)} | train {len(tr)} val {len(va)} test {len(te)}")

    print("searching hyperparameters on the pruned set ...")
    params, vll = search(tr, va, feats, n=60)
    print("  best val logloss", round(vll, 5), params)

    S = fit_stack(tr, va, feats, params)
    pt = stack_predict(S, te)
    print()
    print("=== SINGLE HOLD-OUT "
          f"({te.date.min().date()} .. {te.date.max().date()}) ===")
    yh, ph = both_corners(te.y, pt)
    _, phe = both_corners(te.y, T.baseline_elo(te))
    rows = [T.report("coin_flip", yh, np.full(len(yh), .5)),
            T.report("elo_formula", yh, phe),
            T.report("FINAL_stack", yh, ph)]
    r = pd.DataFrame(rows)
    base = r.loc[r.model == "elo_formula", "brier"].iloc[0]
    r["bss_vs_elo"] = 1 - r.brier / base
    print(r.round(4).to_string(index=False))

    print()
    print("=== WALK-FORWARD BACKTEST (retrain every January) ===")
    wf = walk_forward(X, feats, params, start_year=2015)
    print()
    # Scored in both corner orderings -- see both_corners().
    y2, p2 = both_corners(wf.y, wf.p)
    _, pe2 = both_corners(wf.y, 1/(1+10**(-wf.elo_diff.fillna(0)/400)))
    wfr = pd.DataFrame([
        T.report("coin_flip", y2, np.full(len(y2), .5)),
        T.report("elo_formula", y2, pe2),
        T.report("FINAL_stack", y2, p2)])
    b = wfr.loc[wfr.model == "elo_formula", "brier"].iloc[0]
    l = wfr.loc[wfr.model == "elo_formula", "log_loss"].iloc[0]
    wfr["bss_vs_elo"] = 1 - wfr.brier / b
    wfr["lls_vs_elo"] = 1 - wfr.log_loss / l
    print(wfr.round(4).to_string(index=False))

    rel = reliability(y2, p2, bins=10)
    print(); print("=== RELIABILITY (walk-forward, quantile bins) ===")
    print(rel.round(4).to_string(index=False))

    os.makedirs(OUT, exist_ok=True)
    wf.to_csv(f"{CLEAN}/walkforward.csv", index=False)
    rel.to_csv(f"{CLEAN}/reliability.csv", index=False)
    ship = refit_all(S, X, params)
    fit_through = str(X.date.max().date())
    print(f"\nrefitted on all {len(X):,} fights through {fit_through} "
          f"({ship['xgb'].n_estimators} trees, blend_w={ship['w']:.2f})")
    pickle.dump({"stack": ship, "params": params, "feats": feats,
                 "min_year": MIN_YEAR}, open(f"{OUT}/stack.pkl", "wb"))
    # MERGE, do not clobber: report.json also carries the market scoreboard
    # (written by scoreboard.py) and the version string. A plain json.dump here
    # silently dropped both, and the API fell back to reporting version 2.0.0
    # with no market table at all.
    prev = {}
    if os.path.exists(f"{OUT}/report.json"):
        try:
            prev = json.load(open(f"{OUT}/report.json"))
        except Exception:
            prev = {}
    prev.update({"params": params, "features": feats,
                 "n_candidates": len(all_feats),
                 "walkforward": wfr.to_dict("records"),
                 "holdout": r.to_dict("records"),
                 "version": VERSION,
                 "fit_through": fit_through, "n_fit": int(len(X)),
                 "trained_at": pd.Timestamp.utcnow().isoformat()})
    json.dump(prev, open(f"{OUT}/report.json", "w"), indent=1)
    print("\nsaved models/stack.pkl + report.json")
