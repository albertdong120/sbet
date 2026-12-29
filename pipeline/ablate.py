"""
Which features actually earn their place?

Two independent views, because either alone can mislead:

  PERMUTATION IMPORTANCE  shuffle one column in the test set and see how much
                          log loss gets worse. Measures what the trained model
                          actually leans on.
  GROUP ABLATION          delete a whole family of features and retrain from
                          scratch. Measures what the model would lose if it had
                          never had them -- which is different, because
                          correlated features cover for each other under
                          permutation.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import xgboost as xgb

warnings.filterwarnings("ignore")
import train as T
import featurize as FZ

GROUPS = {
    "opponent-adjusted": lambda c: c.startswith("rel_"),
    "ko-recovery": lambda c: any(c.startswith(k) for k in
                  ("ko_last", "ko_losses", "days_since_ko", "head_absorbed",
                   "quick_turnaround")),
    "elo":        lambda c: c.startswith("elo") or c.startswith("avg_opp"),
    "striking":   lambda c: any(k in c for k in
                  ("slpm", "sapm", "str_net", "damage_ratio", "str_acc",
                   "str_def", "kd_per15", "kd_taken", "power_index",
                   "head_share", "body_share", "leg_share", "dist_share",
                   "ground_share", "str_off_vs_def")),
    "grappling":  lambda c: any(k in c for k in
                  ("td_", "sub_att", "ctrl_", "rev_per15", "grappler_vs")),
    "durability": lambda c: any(k in c for k in
                  ("finish_rate", "ko_rate", "sub_rate", "dec_rate",
                   "ko_loss", "sub_loss", "ko_losses_3y", "avg_fight_mins",
                   "cardio_ratio", "damage_taken", "power_vs_chin")),
    "record":     lambda c: any(k in c for k in
                  ("win_pct", "win_streak", "loss_streak", "n_fights",
                   "career_mins", "avg_opp_elo", "title_bouts", "five_rounders")),
    "physical":   lambda c: any(k in c for k in
                  ("age_", "height_", "reach_", "southpaw", "stance_")),
    # NOTE: est_fight_night_lbs_diff was originally missing from this list,
    # which made the whole weight group look worthless in ablation while that
    # single feature ranked 5th individually. A group predicate that misses its
    # own most important member is a silent measurement bug.
    "weight":     lambda c: any(k in c for k in
                  ("listed_lbs", "size_for_div", "div_move", "divmove", "frame_",
                   "frame_index", "est_fight_night", "cut_load", "rehydration",
                   "div_changes", "div_ordinal", "div_exp", "div_debut",
                   "is_catchweight")),
    "rounds/cardio": lambda c: any(k in c for k in
                  ("sched_rounds", "is_five_round", "cardio", "gastank_x",
                   "latefinish_x", "five_rounders")),
    "context":    lambda c: c in ("is_womens", "year", "layoff_days_diff",
                                  "pace_mismatch", "is_ufc", "ref_stoppage_rate"),
    # New in v2.5: symmetric "how does this fight end" terms. They exist for the
    # method model; the winner model's selection is free to ignore them, and
    # this group tells us whether it should.
    # NB: cut_load_sum and frame_index_sum are older symmetric columns that
    # happen to end in _sum and belong to "weight", so match the SUMMABLE list
    # itself rather than the suffix.
    "fight-shape":lambda c: c.endswith("_pressure") or (
        c.endswith("_sum") and c[:-4] in FZ.SUMMABLE),
    "distance":   lambda c: c in ("sched_rounds", "extra_rounds", "max_minutes") \
                            or c.endswith("_x_rounds"),
    "bonuses":    lambda c: c.startswith("perf_bonus") or c.startswith("fotn"),
}


def fit_xgb(tr, va, feats, params, seed=7):
    trm = pd.concat([tr, T.mirror(tr, feats)], ignore_index=True)
    vam = pd.concat([va, T.mirror(va, feats)], ignore_index=True)
    m = xgb.XGBClassifier(n_estimators=4000, objective="binary:logistic",
                          eval_metric="logloss", early_stopping_rounds=120,
                          tree_method="hist", random_state=seed,
                          monotone_constraints=T.monotone_str(feats), **params)
    m.fit(trm[feats], trm["y"], eval_set=[(vam[feats], vam["y"])], verbose=False)
    return m


def permutation_importance(model, te, feats, n_rep=8, seed=7):
    rng = np.random.default_rng(seed)
    base = log_loss(te.y, np.clip(T.symmetric_predict(model, te, feats), 1e-6, 1 - 1e-6))
    out = []
    for c in feats:
        deltas = []
        for _ in range(n_rep):
            d = te.copy()
            d[c] = rng.permutation(d[c].values)
            p = np.clip(T.symmetric_predict(model, d, feats), 1e-6, 1 - 1e-6)
            deltas.append(log_loss(d.y, p) - base)
        out.append({"feature": c, "delta_logloss": float(np.mean(deltas)),
                    "sd": float(np.std(deltas))})
    return pd.DataFrame(out).sort_values("delta_logloss", ascending=False)


def group_ablation(tr, va, te, feats, params):
    def score(fs):
        m = fit_xgb(tr, va, fs, params)
        p = np.clip(T.symmetric_predict(m, te, fs), 1e-6, 1 - 1e-6)
        return log_loss(te.y, p), float((p >= .5).astype(int).eq
                                        if False else (( (p>=.5).astype(int)==te.y.values).mean()))
    full_ll, full_acc = score(feats)
    rows = [{"dropped": "(nothing)", "n_feats": len(feats),
             "log_loss": full_ll, "accuracy": full_acc, "damage": 0.0}]
    for name, pred in GROUPS.items():
        keep = [c for c in feats if not pred(c)]
        if len(keep) == len(feats):
            continue
        ll, acc = score(keep)
        rows.append({"dropped": name, "n_feats": len(keep), "log_loss": ll,
                     "accuracy": acc, "damage": ll - full_ll})
    return pd.DataFrame(rows).sort_values("damage", ascending=False)
