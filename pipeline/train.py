"""
Training, tuning, calibration and honest evaluation.

Design decisions worth knowing about:

  MIRRORING       every fight enters training twice, as (A,B) and (B,A) with
                  the label flipped. This makes the training label base rate
                  exactly 50% and removes any possibility of learning "the
                  first-listed fighter wins" -- which in raw ufcstats data
                  happens 64% of the time.

  SYMMETRISATION  at prediction time we average p(A,B) with 1 - p(B,A). Trees
                  split on thresholds, so a model trained on mirrored data is
                  only approximately symmetric; this makes it exact.

  SPLITS          strictly chronological. Random k-fold would train on 2024 to
                  predict 2019 and every number would be a lie.

  OBJECTIVE       log loss, not accuracy. We need a trustworthy probability,
                  and accuracy does not care how confident a wrong answer was.
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression

import featurize as FZ
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, accuracy_score
import xgboost as xgb

CLEAN = os.path.join(os.path.dirname(__file__), "..", "data", "clean")
MODELS = os.path.join(os.path.dirname(__file__), "..", "api", "models")

# Two traps live in the symmetric set.
#   grappler_vs_striker = (a_td - a_slpm) * (b_slpm - b_td) is a PRODUCT of two
#   antisymmetric terms, so swapping the corners gives the same value. It reads
#   like a directional feature but it measures how much of a style CLASH the
#   fight is, not who benefits. Negating it (as an earlier version did) feeds
#   the mirrored copy a contradictory value and hands the model a back-door
#   corner signal.
#   pace_mismatch is an absolute value, likewise symmetric.
# The classification itself lives in featurize.py, beside the code that builds
# the columns, so the training mirror and the serving swap cannot disagree --
# they did, and it cost three real features. symcheck.py verifies it against
# actual rows.
SYMMETRIC = FZ.SYMMETRIC
ANTISYM_EXTRA = FZ.ANTISYM_EXTRA
DROP = {"fight_id", "date", "fighter_a", "fighter_b", "division", "winner",
        "y", "promotion"}


# ---------------------------------------------------------------------------
# Monotonic constraints.
#
# Measured, not assumed: adding these was the single largest training-side gain
# in the trials (-0.0018 validation log loss alone, -0.0039 combined with
# heavier leaf regularisation). On ~7k rows the trees will otherwise happily
# learn that a LARGER Elo edge means a LOWER win probability in some corner of
# the feature space, purely from noise. Forbidding that is free accuracy.
#
# Only features whose direction is beyond argument are constrained.
MONO_UP = {
    "elo_diff", "elo_str_diff", "elo_grp_diff", "elo_peak_diff", "elo_trend_diff",
    "win_pct_diff", "win_pct_l5_diff", "win_streak_diff", "str_acc_diff",
    "str_def_diff", "td_acc_diff", "td_def_diff", "ctrl_pct_diff", "kd_per15_diff",
    "rel_offense_diff", "rel_defense_diff", "rel_off_vs_rel_def", "rel_control_diff",
    "rel_takedown_diff", "str_off_vs_def", "td_off_vs_def", "slpm_diff",
    "finish_rate_diff", "h2h_edge", "common_opp_mean", "common_opp_sum",
    "subs_vs_subdefence", "experience_certainty", "momentum_x_youth",
    "power_vs_chin",
}
MONO_DOWN = {
    "age_diff", "sapm_diff", "kd_taken_per15_diff", "ko_loss_rate_diff",
    "damage_taken_diff", "loss_streak_diff", "td_absorbed_per15_diff",
    "ctrl_conceded_pct_diff", "sub_loss_rate_diff", "ko_losses_12m_diff",
    "ko_losses_24m_diff", "ko_losses_3y_diff", "ko_last_fight_diff",
}


def monotone_for(feats: list[str]) -> dict:
    return {c: (1 if c in MONO_UP else (-1 if c in MONO_DOWN else 0)) for c in feats}


def monotone_str(feats: list[str]) -> str:
    m = monotone_for(feats)
    return "(" + ",".join(str(m[c]) for c in feats) + ")"


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in DROP]


def mirror(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Return the corner-swapped copy of every row."""
    m = df.copy()
    for c in feats:
        if c in SYMMETRIC:
            continue
        if c.endswith("_diff") or c in ANTISYM_EXTRA:
            m[c] = -m[c]
    # div_move_a / div_move_b are a pair, so they swap rather than negate
    if "div_move_a" in m and "div_move_b" in m:
        m["div_move_a"], m["div_move_b"] = df["div_move_b"].values, df["div_move_a"].values
    m["y"] = 1 - m["y"]
    m["fighter_a"], m["fighter_b"] = df["fighter_b"].values, df["fighter_a"].values
    return m


def load(min_year: int) -> pd.DataFrame:
    X = pd.read_csv(f"{CLEAN}/features.csv", parse_dates=["date"])
    X = X[X.winner.isin(["a", "b"])].copy()
    X["y"] = (X.winner == "a").astype(int)
    X = X[X.date.dt.year >= min_year].sort_values("date").reset_index(drop=True)
    return X


# Fixed hold-out dates. Every experiment is judged on the SAME fights, so
# changing the training window changes only the training window -- otherwise
# you are comparing scores from different eras and learning nothing.
VAL_START = pd.Timestamp("2023-07-01")
TEST_START = pd.Timestamp("2025-01-01")


def chrono_split(X: pd.DataFrame, val_start=VAL_START, test_start=TEST_START):
    tr = X[X.date < val_start].copy()
    va = X[(X.date >= val_start) & (X.date < test_start)].copy()
    te = X[X.date >= test_start].copy()
    return tr, va, te


def symmetric_predict(model, df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """p = (p(A,B) + 1 - p(B,A)) / 2  -> exactly antisymmetric."""
    fwd = model.predict_proba(df[feats])[:, 1]
    rev = model.predict_proba(mirror(df, feats)[feats])[:, 1]
    return (fwd + (1.0 - rev)) / 2.0


# ------------------------------------------------------------------ metrics
def ece(y, p, bins=10):
    """Expected calibration error on equal-frequency (quantile) bins."""
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    if np.allclose(p, p[0]):
        return float(abs(y.mean() - p[0]))
    q = pd.qcut(pd.Series(p), bins, duplicates="drop", labels=False).to_numpy()
    d = pd.DataFrame({"y": y, "p": p, "q": q})
    g = d.groupby("q").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    return float((g.n * (g.obs - g.pred).abs()).sum() / g.n.sum())


def report(name, y, p) -> dict:
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    return {
        "model": name,
        "n": int(len(y)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "ece": ece(y, p),
    }


def skill(metric_model, metric_base):
    """Brier/log-loss skill score. >0 means better than the baseline."""
    return float(1.0 - metric_model / metric_base) if metric_base else float("nan")


# --------------------------------------------------------------- baselines
def baseline_coinflip(df): return np.full(len(df), 0.5)


def baseline_elo(df):
    """Elo's own closed-form prediction. The 'obvious pick' benchmark."""
    d = df["elo_diff"].fillna(0.0).values
    return 1.0 / (1.0 + 10 ** (-d / 400.0))


def baseline_logreg(tr, te, feats):
    pipe = make_pipeline(SimpleImputer(strategy="median"),
                         StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.1))
    trm = pd.concat([tr, mirror(tr, feats)], ignore_index=True)
    pipe.fit(trm[feats], trm["y"])
    return pipe, symmetric_predict(pipe, te, feats)


# --------------------------------------------------------------------- run
def run(min_year=2010, seed=7, n_search=40, verbose=True):
    X = load(min_year)
    feats = feature_cols(X)
    tr, va, te = chrono_split(X)
    trm = pd.concat([tr, mirror(tr, feats)], ignore_index=True)
    vam = pd.concat([va, mirror(va, feats)], ignore_index=True)

    if verbose:
        print(f"window >= {min_year}: {len(X)} fights "
              f"| train {len(tr)} ({tr.date.min().date()}..{tr.date.max().date()})"
              f" | val {len(va)} | test {len(te)} "
              f"({te.date.min().date()}..{te.date.max().date()})")

    rng = np.random.default_rng(seed)
    grid = dict(
        max_depth=[2, 3, 4, 5],
        learning_rate=[0.01, 0.02, 0.03, 0.05],
        subsample=[0.6, 0.7, 0.8, 0.9],
        colsample_bytree=[0.4, 0.5, 0.6, 0.8],
        min_child_weight=[5, 10, 20, 40],
        reg_lambda=[1.0, 3.0, 10.0, 30.0],
        reg_alpha=[0.0, 0.5, 2.0],
        gamma=[0.0, 0.5, 2.0],
    )

    best = None
    for _ in range(n_search):
        p = {k: rng.choice(v).item() for k, v in grid.items()}
        m = xgb.XGBClassifier(
            n_estimators=3000, objective="binary:logistic", eval_metric="logloss",
            early_stopping_rounds=100, tree_method="hist", random_state=seed, **p)
        m.fit(trm[feats], trm["y"], eval_set=[(vam[feats], vam["y"])], verbose=False)
        pv = symmetric_predict(m, va, feats)
        ll = log_loss(va["y"], np.clip(pv, 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, p, m.best_iteration, m)
            if verbose:
                print(f"  new best val logloss {ll:.5f}  iters={m.best_iteration}  {p}")

    val_ll, params, n_iter, model = best

    # ---- calibrate on validation, then judge on test ----------------------
    pv = symmetric_predict(model, va, feats)
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, va["y"])
    platt = LogisticRegression().fit(
        np.log(np.clip(pv, 1e-6, 1 - 1e-6) / (1 - np.clip(pv, 1e-6, 1 - 1e-6))).reshape(-1, 1),
        va["y"])

    pt_raw = symmetric_predict(model, te, feats)
    logit = np.log(np.clip(pt_raw, 1e-6, 1 - 1e-6) / (1 - np.clip(pt_raw, 1e-6, 1 - 1e-6)))
    cands = {
        "xgb_raw": pt_raw,
        "xgb_isotonic": iso.predict(pt_raw),
        "xgb_platt": platt.predict_proba(logit.reshape(-1, 1))[:, 1],
    }

    # ---- ensemble: blend XGB with logistic regression -------------------
    # On ~5k rows these two are near-tied, and near-tied models with different
    # inductive biases almost always average better than either alone. The
    # blend weight is chosen on validation, never on test.
    lr_pipe, plog = baseline_logreg(tr, te, feats)
    plog_va = symmetric_predict(lr_pipe, va, feats)
    best_w, best_wll = 0.5, np.inf
    for w in np.arange(0, 1.01, 0.05):
        blend = w * pv + (1 - w) * plog_va
        ll = log_loss(va["y"], np.clip(blend, 1e-6, 1 - 1e-6))
        if ll < best_wll:
            best_wll, best_w = ll, float(w)
    ens_va = best_w * pv + (1 - best_w) * plog_va
    iso_ens = IsotonicRegression(out_of_bounds="clip").fit(ens_va, va["y"])
    lg_ens = np.log(np.clip(ens_va, 1e-6, 1-1e-6) / (1 - np.clip(ens_va, 1e-6, 1-1e-6)))
    platt_ens = LogisticRegression().fit(lg_ens.reshape(-1, 1), va["y"])

    ens_te = best_w * pt_raw + (1 - best_w) * plog
    lg_te = np.log(np.clip(ens_te, 1e-6, 1-1e-6) / (1 - np.clip(ens_te, 1e-6, 1-1e-6)))
    cands["ensemble_raw"] = ens_te
    cands["ensemble_isotonic"] = iso_ens.predict(ens_te)
    cands["ensemble_platt"] = platt_ens.predict_proba(lg_te.reshape(-1, 1))[:, 1]

    rows = [report("coin_flip", te.y, baseline_coinflip(te)),
            report("elo_formula", te.y, baseline_elo(te)),
            report("logistic_regression", te.y, plog)]
    for k, v in cands.items():
        rows.append(report(k, te.y, np.clip(v, 1e-6, 1 - 1e-6)))

    res = pd.DataFrame(rows)
    base_ll = res.loc[res.model == "elo_formula", "log_loss"].iloc[0]
    base_br = res.loc[res.model == "elo_formula", "brier"].iloc[0]
    cf_br = res.loc[res.model == "coin_flip", "brier"].iloc[0]
    res["bss_vs_elo"] = res.brier.map(lambda b: skill(b, base_br))
    res["bss_vs_coinflip"] = res.brier.map(lambda b: skill(b, cf_br))
    res["lls_vs_elo"] = res.log_loss.map(lambda l: skill(l, base_ll))

    return dict(model=model, iso=iso, platt=platt, feats=feats, params=params,
                n_iter=n_iter, val_logloss=val_ll, results=res,
                splits=(tr, va, te), X=X, lr_pipe=lr_pipe, blend_w=best_w,
                iso_ens=iso_ens, platt_ens=platt_ens)


if __name__ == "__main__":
    import sys
    yr = int(sys.argv[1]) if len(sys.argv) > 1 else 2015
    out = run(min_year=yr, n_search=int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    pd.set_option("display.width", 200)
    print()
    print(out["results"].round(4).to_string(index=False))
