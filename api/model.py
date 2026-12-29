"""
sbet UFC model, v2.

  algorithm   XGBoost + logistic regression, blended, Platt-calibrated
  data        ufcstats via a stable-id archive: UFC + PRIDE + Strikeforce + WEC
  features    selected on validation from a larger candidate pool
  symmetry    P(A beats B) + P(B beats A) == 1 exactly
  odds        NEVER an input. Used only as a scoreboard on /model.

Loaded from xgb.json + linear.json + model_state.json -- no pickle, so no
scikit-learn version to match at serving time.
"""
from __future__ import annotations
import json, os, sys
from typing import Any, Dict, List, Optional

import pandas as pd

HERE = os.path.dirname(__file__)
MODELS = os.path.join(HERE, "models")
REPORTS = os.path.join(HERE, "reports")
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import infer as INFER  # noqa: E402

IS_PLACEHOLDER = False
_pred: Optional[INFER.Predictor] = None
_report = None
_dur = None          # duration model; optional, like the method panel


def _load():
    global _pred, _report
    if _pred is not None:
        return
    _pred = INFER.Predictor(MODELS)
    with open(os.path.join(MODELS, "report.json")) as fh:
        _report = json.load(fh)
    _load_duration()


def _load_duration() -> None:
    """Optional: if the duration artifacts are absent the panel is omitted
    rather than the API failing to start. Same contract as the method model."""
    global _dur
    if _dur is not None:
        return
    try:
        import duration_infer as DUR
        _dur = DUR.DurationPredictor(MODELS)
    except Exception:
        _dur = False


LABELS = {
    "age_diff": "Age difference", "age_max": "Older fighter's age",
    "elo_diff": "Elo difference", "elo_str_diff": "Striking Elo",
    "elo_grp_diff": "Grappling Elo", "elo_peak_diff": "Peak Elo",
    "elo_trend_diff": "Elo momentum", "avg_opp_elo_diff": "Strength of schedule",
    "rel_offense_diff": "Opponent-adjusted offense",
    "rel_defense_diff": "Opponent-adjusted defense",
    "rel_takedown_diff": "Opponent-adjusted takedowns",
    "rel_control_diff": "Opponent-adjusted control",
    "rel_off_vs_rel_def": "Adjusted offense vs their defense",
    "slpm_diff": "Sig. strikes landed /min", "sapm_diff": "Sig. strikes absorbed /min",
    "str_acc_diff": "Striking accuracy", "str_def_diff": "Striking defense",
    "kd_per15_diff": "Knockdown rate", "kd_taken_per15_diff": "Knockdowns absorbed",
    "head_share_diff": "Head-strike share", "body_share_diff": "Body-strike share",
    "leg_share_diff": "Leg-strike share", "dist_share_diff": "Distance-striking share",
    "ground_share_diff": "Ground-striking share",
    "td_per15_diff": "Takedowns /15", "td_acc_diff": "Takedown accuracy",
    "td_def_diff": "Takedown defense", "td_absorbed_per15_diff": "Takedowns conceded",
    "sub_att_per15_diff": "Submission attempts /15", "ctrl_pct_diff": "Ground control %",
    "ctrl_conceded_pct_diff": "Control conceded %",
    "td_off_vs_def": "Takedowns vs their defense",
    "str_off_vs_def": "Striking vs their defense",
    "ctrl_vs_tddef": "Control vs their TD defense",
    "power_vs_chin": "Power vs their chin", "grappler_vs_striker": "Style-clash index",
    "pace_mismatch": "Pace mismatch",
    "finish_rate_diff": "Finish rate", "ko_rate_diff": "KO rate",
    "sub_rate_diff": "Submission rate", "r1_finish_rate_diff": "Round-1 finish rate",
    "late_finish_rate_diff": "Late-round finish rate", "dec_rate_diff": "Decision rate",
    "ko_loss_rate_diff": "KO-loss rate (chin)", "sub_loss_rate_diff": "Submission-loss rate",
    "cardio_ratio_diff": "Cardio ratio", "damage_taken_diff": "Career damage absorbed",
    "avg_fight_mins_diff": "Average fight length",
    "ko_last_fight_diff": "Knocked out last time out",
    "ko_losses_12m_diff": "KO losses, last 12 months",
    "ko_losses_24m_diff": "KO losses, last 24 months",
    "ko_losses_3y_diff": "KO losses, last 3 years",
    "days_since_ko_loss_diff": "Days since last knockout loss",
    "head_absorbed_l3_diff": "Head strikes absorbed, last 3 fights",
    "quick_turnaround_after_ko_diff": "Quick return after a knockout",
    "perf_bonus_rate_diff": "Performance-bonus rate",
    "fotn_rate_diff": "Fight-of-the-Night rate",
    "n_fights_diff": "Total pro experience", "n_ufc_diff": "UFC experience",
    "n_pre_ufc_diff": "Pre-UFC (PRIDE/SF/WEC) experience",
    "career_mins_diff": "Career cage minutes", "win_pct_diff": "Career win rate",
    "win_pct_l5_diff": "Recent form (last 5)", "win_streak_diff": "Win streak",
    "loss_streak_diff": "Loss streak", "title_bouts_diff": "Title-fight experience",
    "five_rounders_diff": "5-round experience", "layoff_days_diff": "Layoff difference",
    "height_diff": "Height difference", "reach_diff": "Reach difference",
    "southpaw_diff": "Southpaw edge", "stance_mismatch": "Stance mismatch",
    "listed_lbs_diff": "Walk-around weight difference",
    "size_for_div_diff": "Size for the division",
    "div_move_diff": "Division-move difference", "div_move_a": "Red corner division move",
    "div_move_b": "Blue corner division move", "div_exp_diff": "Experience in this division",
    "div_debut_diff": "Division debut", "div_changes_diff": "Division changes",
    "divmove_x_power": "Division move x power", "divmove_x_size": "Division move x size",
    "divmove_x_finish": "Division move x finishing",
    "frame_h_z_diff": "Height vs division average",
    "frame_r_z_diff": "Reach vs division average",
    "sched_rounds": "Scheduled rounds", "extra_rounds": "Championship distance",
    "max_minutes": "Maximum fight length", "ko_pressure": "Combined KO pressure",
    "sub_pressure": "Combined submission pressure",
    "is_catchweight": "Catchweight",
    "is_womens": "Women's division", "div_ordinal": "Weight class",
    "year": "Era", "is_ufc": "UFC bout",
    "cardio_x_rounds": "Cardio x rounds",
    "latefinish_x_rounds": "Late finishing x rounds", "gastank_x_rounds": "Mileage x rounds",
    "ko_pressure_x_rounds": "Combined KO pressure x distance",
    "sub_pressure_x_rounds": "Combined sub pressure x distance",
    "finish_rate_x_rounds": "Combined finishing x distance",
    "latefinish_sum_x_rounds": "Combined late finishing x distance",
    "cardio_sum_x_rounds": "Combined cardio x distance",
    "ref_stoppage_rate": "Referee stoppage tendency",
}

GROUP_OF = [
    ("rel_", "Opponent-adjusted"), ("elo", "Rating"), ("avg_opp", "Rating"),
    ("ko_last", "KO recovery"), ("ko_losses", "KO recovery"),
    ("days_since_ko", "KO recovery"), ("head_absorbed", "KO recovery"),
    ("quick_turnaround", "KO recovery"),
    ("listed_lbs", "Weight"), ("size_for_div", "Weight"), ("div_move", "Weight"),
    ("divmove", "Weight"), ("frame_", "Weight"), ("div_exp", "Weight"),
    ("div_debut", "Weight"), ("div_changes", "Weight"), ("div_ordinal", "Weight"),
    ("is_catchweight", "Weight"),
    ("extra_rounds", "Distance"), ("max_minutes", "Distance"),
    ("sched_rounds", "Distance"),
    ("ko_pressure", "Fight shape"), ("sub_pressure", "Fight shape"),
    ("td_", "Grappling"), ("sub_att", "Grappling"), ("ctrl_", "Grappling"),
    ("grappler_vs", "Grappling"),
    ("slpm", "Striking"), ("sapm", "Striking"), ("str_", "Striking"),
    ("kd_", "Striking"), ("head_share", "Striking"), ("body_share", "Striking"),
    ("leg_share", "Striking"), ("dist_share", "Striking"), ("ground_share", "Striking"),
    ("pace_", "Striking"),
    ("finish", "Durability"), ("ko_rate", "Durability"), ("sub_rate", "Durability"),
    ("sub_loss", "Durability"), ("ko_loss_rate", "Durability"),
    ("cardio", "Durability"), ("damage_", "Durability"), ("avg_fight", "Durability"),
    ("dec_rate", "Durability"), ("power_vs_chin", "Durability"),
    ("perf_bonus", "Record"), ("fotn", "Record"), ("n_fights", "Record"),
    ("n_ufc", "Record"), ("n_pre_ufc", "Record"), ("career_mins", "Record"),
    ("win_", "Record"), ("loss_", "Record"), ("title_bouts", "Record"),
    ("five_rounders", "Record"),
    ("age_", "Physical"), ("height_", "Physical"), ("reach_", "Physical"),
    ("southpaw", "Physical"), ("stance_", "Physical"),
]


def label_for(k):
    if k in LABELS:
        return LABELS[k]
    # The _sum family describes the PAIRING, not either fighter -- "both men
    # hit hard" rather than "A hits harder". Label it that way so the UI does
    # not read them as differences.
    if k.endswith("_sum"):
        base = LABELS.get(k[:-4] + "_diff")
        if not base:
            return "Combined " + k[:-4].replace("_", " ")
        # Do not lowercase an acronym: "KO rate" must not become "kO rate".
        head = base if (len(base) > 1 and base[1].isupper()) \
            else base[0].lower() + base[1:]
        return f"Combined {head}"
    return k.replace("_diff", "").replace("_", " ").capitalize()
def group_for(k):
    for pre, g in GROUP_OF:
        if k.startswith(pre):
            return g
    return "Context"


# ------------------------------------------------------------------ public
def fighters() -> List[dict]:
    _load(); return _pred.state["fighters"]


def fighter(fid: str) -> Optional[dict]:
    _load(); return _pred.by_id.get(fid)


def divisions() -> Dict[str, str]:
    _load(); return _pred.state["divisions"]


def data_through() -> str:
    _load(); return _pred.state["data_through"]


def predict(a_id: str, b_id: str, ctx: Optional[dict] = None) -> Dict[str, Any]:
    _load()
    A, B = _pred.by_id[a_id], _pred.by_id[b_id]
    c = dict(ctx or {})
    if c.get("div_ordinal") is None:
        da, db = A.get("div_ordinal"), B.get("div_ordinal")
        c["div_ordinal"] = max([d for d in (da, db) if d is not None], default=None)
    c.setdefault("sched_rounds", 3)
    c.setdefault("is_womens", bool(A.get("is_womens")))
    c.setdefault("date", pd.Timestamp.today().strftime("%Y-%m-%d"))

    r = _pred.predict(A, B, c)
    contribs = sorted(
        [{"key": s["feature"], "label": label_for(s["feature"]),
          "group": group_for(s["feature"]),
          "raw": None if s["value"] != s["value"] else round(s["value"], 3),
          "shap": round(s["shap"], 4)} for s in r["shap"]],
        key=lambda x: abs(x["shap"]), reverse=True)
    out = {"prob_a": round(r["prob_a"], 4), "prob_b": round(r["prob_b"], 4),
           "logit": round(r["logit_uncalibrated"], 4), "base_logit": 0.0,
           "features": contribs, "context": c,
           "model_version": _report.get("version", "2.0.0"), "is_placeholder": False}
    if r.get("method"):
        out["method"] = _method_panel(r["method"])
    if _dur:
        try:
            # Feed the method model's decision probability in as a third
            # estimate, then reconcile the method panel BACK to whatever the
            # duration model settles on. Both panels describe the same event --
            # this fight reaching the judges -- and before this they disagreed
            # by up to 17 points, which is indefensible on one screen.
            md = None
            if r.get("method"):
                md = float(r["method"].get("dec")) if r["method"].get("dec") is not None else None
            dur = _dur.predict(r["features"], method_dec=md)
            out["duration"] = dur
            if r.get("method") and dur.get("decision_prob") is not None:
                out["method"] = _method_panel(_reconcile_method(r["method"],
                                                               dur["decision_prob"]))
        except Exception:
            pass
    try:
        import ood_check
        out["scope"] = ood_check.check(r["features"])
    except Exception:
        pass
    return out


def _reconcile_method(m: dict, p_dec: float) -> dict:
    """Pin the method model's decision mass to the duration model's, and
    rescale KO and submission to fill what is left.

    The two models answer overlapping questions from different heads, so their
    decision probabilities drift apart. The duration model's is the ensemble of
    all three available estimates and measured best on walk-forward, so it wins;
    the method model keeps what it is genuinely better at, which is the SHAPE of
    the finish -- how much of it is knockout versus submission, and which corner
    it belongs to. Ratios inside each group are preserved exactly."""
    out = dict(m)
    fin_old = float(m.get("ko", 0.0)) + float(m.get("sub", 0.0))
    if fin_old <= 0:
        return out
    k = (1.0 - p_dec) / fin_old
    out["ko"] = float(m["ko"]) * k
    out["sub"] = float(m["sub"]) * k
    out["dec"] = float(p_dec)
    out["finish"] = 1.0 - float(p_dec)
    for corner in ("a", "b"):
        for meth in ("ko", "sub"):
            key = f"{corner}_{meth}"
            if key in out:
                out[key] = float(m[key]) * k
        dk = f"{corner}_dec"
        if dk in m and m.get("a_dec") is not None and m.get("b_dec") is not None:
            tot = float(m["a_dec"]) + float(m["b_dec"])
            out[dk] = float(m[dk]) / tot * p_dec if tot > 0 else p_dec / 2.0
    return out


def _method_panel(m: dict) -> Dict[str, Any]:
    """Shape the six joint probabilities for display.

    `by_outcome` is what the prop market prices -- a specific fighter winning a
    specific way. `by_method` is the corner-free version, how this fight ends
    whoever wins, and is the better-calibrated of the two.

    prob_a is NOT recomputed from these. The winner model is the calibrated
    source of truth for who wins; the method sums come close but not identical,
    and showing two different win probabilities would be worse than one.
    """
    names = {"ko": "KO / TKO", "sub": "Submission", "dec": "Decision"}
    return {
        "by_method": [{"key": k, "label": names[k], "p": round(m[k], 4)}
                      for k in ("ko", "sub", "dec")],
        "finish_prob": round(m["finish"], 4),
        "by_outcome": [{"key": k, "corner": k[0], "method": names[k.split("_")[1]],
                        "p": round(m[k], 4)}
                       for k in ("a_ko", "a_sub", "a_dec", "b_ko", "b_sub", "b_dec")],
        "winner_check": round(m["a_ko"] + m["a_sub"] + m["a_dec"], 4),
        "note": "Six-class model over the same features. Prediction only -- it "
                "loses to the prop market; see /api/ufc/method.",
    }


def method_info() -> Dict[str, Any]:
    """The method model's own scoreboard, including why it is not a bet."""
    _load()
    p = os.path.join(REPORTS, "method_report.json")
    if not os.path.exists(p) or getattr(_pred, "method", None) is None:
        return {"available": False,
                "note": "Method model is not deployed in this build."}
    with open(p) as fh:
        rep = json.load(fh)
    meta = _pred.method["meta"]
    return {"available": True, "classes": meta["classes"],
            "n_features": len(meta["features"]),
            "temperature": meta.get("temperature"),
            "bettable": False, **rep}


def model_info() -> Dict[str, Any]:
    _load()
    wf = {r["model"]: r for r in _report.get("walkforward", [])}
    mk = {r["model"]: r for r in _report.get("market", [])}
    m = wf.get("FINAL_stack", {})
    return {
        "version": _report.get("version", "2.0.0"), "is_placeholder": False,
        "algorithm": "XGBoost + logistic regression, blended and Platt-calibrated",
        "trained_at": _report.get("trained_at"),
        "data_through": _pred.state["data_through"],
        "train_window": f"{_pred.cfg.get('min_year', 2010)}-present",
        "n_features": len(_pred.feats),
        "n_candidate_features": _report.get("n_candidates"),
        "n_fighters": _pred.state["n_fighters"],
        "hyperparameters": _report.get("params", {}),
        "features": _pred.feats,
        "metrics": {k: m.get(k) for k in ("n", "log_loss", "brier", "auc", "accuracy", "ece")},
        "baselines": [{**wf.get(k, {}), "model": k} for k in ("coin_flip", "elo_formula")],
        "market": [mk.get(k, {}) for k in ("market", "model", "always_favourite") if mk.get(k)],
        "betting_roi": _report.get("betting_roi", []),
        "price_bands": _report.get("price_bands", []),
        "by_year": _report.get("by_year", []),
        "note": "Walk-forward backtest: retrained every January, scored only on the "
                "fights that followed, evaluated in both corner orderings. Betting "
                "odds are never model inputs -- they appear here purely as a scoreboard.",
    }


def reliability_curve() -> Dict[str, Any]:
    _load()
    df = pd.read_csv(os.path.join(REPORTS, "reliability.csv"))
    bins = [{"lo": float(r.lo), "hi": float(r.hi), "predicted": float(r.predicted),
             "observed": float(r.observed), "n": int(r.n), "ci_lo": float(r.ci_lo),
             "ci_hi": float(r.ci_hi)} for r in df.itertuples(index=False)]
    tot = sum(b["n"] for b in bins)
    e = sum(b["n"] * abs(b["observed"] - b["predicted"]) for b in bins) / tot
    return {"bins": bins, "ece": round(e, 4), "n": tot, "is_placeholder": False,
            "method": "walk-forward backtest, equal-frequency bins, 95% Wilson intervals"}


def importance() -> Dict[str, Any]:
    _load()
    pi = pd.read_csv(os.path.join(REPORTS, "perm_importance_val.csv"))
    used = set(_pred.feats)
    out = {"permutation": [
        {"key": r.feature, "label": label_for(r.feature), "group": group_for(r.feature),
         "delta_logloss": round(float(r.delta_logloss), 5), "sd": round(float(r.sd), 5),
         "in_model": r.feature in used} for r in pi.itertuples(index=False)], "groups": []}
    ga = os.path.join(REPORTS, "group_ablation.csv")
    if os.path.exists(ga):
        g = pd.read_csv(ga)
        out["groups"] = [{"group": r.dropped, "n_feats": int(r.n),
                          "val_logloss": round(float(r.val_logloss), 5),
                          "damage": round(float(r.damage), 5)} for r in g.itertuples(index=False)]
    return out


def audit() -> Dict[str, Any]:
    """The per-feature weighting audit.

    Distinct from importance(): that asks which features the model leans on,
    this asks whether it leans on them by the right amount. A feature can be
    the most important column in the model and perfectly weighted (age_diff),
    or barely used and still mis-weighted.

    Everything is read from api/reports/. Missing files degrade to empty
    sections rather than a 500, because these artifacts are produced by an
    audit run that is not part of the weekly refresh.
    """
    def _csv(name, cols=None, n=None, sort=None, asc=True):
        p = os.path.join(REPORTS, name)
        if not os.path.exists(p):
            return []
        d = pd.read_csv(p)
        if sort and sort in d.columns:
            d = d.sort_values(sort, ascending=asc)
        if cols:
            d = d[[c for c in cols if c in d.columns]]
        if n:
            d = d.head(n)
        return json.loads(d.round(6).to_json(orient="records"))

    screen_w = _csv("audit_screen_winner.csv",
                    ["feature", "test", "coef", "lo", "hi", "p", "q_value", "loyo"],
                    n=25, sort="p")
    screen_m = _csv("audit_screen_method.csv",
                    ["feature", "axis", "test", "coef_ko", "coef_sub", "p", "q_value"],
                    n=25, sort="p")
    inter = _csv("audit_interact_winner.csv", ["x", "m", "k", "p", "q_value"],
                 n=15, sort="p")
    lofo_w = _csv("audit_lofo_winner.csv", ["feature", "ll", "damage"],
                  sort="damage", asc=False)
    lofo_m = _csv("audit_lofo_method.csv", ["feature", "ll", "damage"],
                  sort="damage", asc=False)
    verify = _csv("audit_method_verify.csv",
                  ["feature", "p_bare", "p_year", "loyo", "verdict"], n=20,
                  sort="p_year")

    n_w = len(screen_w) and sum(1 for r in screen_w if r.get("q_value", 1) <= 0.10)
    n_m = sum(1 for r in screen_m if r.get("q_value", 1) <= 0.10)
    return {
        "available": bool(screen_w or screen_m),
        "winner": {"screen": screen_w, "interactions": inter, "lofo": lofo_w,
                   "n_flagged": int(n_w)},
        "method": {"screen": screen_m, "verify": verify, "lofo": lofo_m,
                   "n_flagged": int(n_m)},
        "headline": {
            "winner_tests": 2631,
            "winner_survivors": 0,
            "method_tests": 157,
            "method_survivors": 17,
            "method_loyo_gain": -0.00483,
            "method_prospective_delta": 0.00241,
            "prune_penalty": 0.01094,
        },
        "note": ("Winner model: 2,631 tests, none survive Benjamini-Hochberg at "
                 "q=0.10, and the scan produces fewer small p-values than chance. "
                 "Method model: 17 survive on the finish axis and hold against "
                 "calibration confounds, but the correction built from them does "
                 "NOT survive a prospective test (+0.0024 mlogloss), so nothing "
                 "was shipped. Leave-one-out damage below is NOT a pruning "
                 "instruction: dropping every feature with negative damage costs "
                 "+0.011 log loss on held-out years."),
    }


def duration_meta() -> Dict[str, Any]:
    """Measured walk-forward performance of the duration model, or {}."""
    _load()
    if not _dur:
        return {}
    return {"measured": _dur.meta.get("measured", {}),
            "n_features": len(_dur.meta.get("features", [])),
            "min_year": _dur.meta.get("min_year")}
