"""
Serving path for the duration model.

Takes the SAME feature row the winner model builds (infer.Predictor.build_row),
applies the duration-specific transforms, and runs four heads over it. Returns
the round distribution, the derived market prices, and fair American odds.

Moneyline features are absent for a hypothetical matchup; they are left as NaN
and flagged with ml_missing, which is exactly how they appear in training for
the 23% of fights with no odds. XGBoost routes NaN down its learned default
branch, so this degrades rather than breaks.
"""
from __future__ import annotations
import json, math, os
import numpy as np, pandas as pd

import duration_features as F

CUT = {"over_15": "7:30", "over_25": "12:30", "over_45": "22:30"}


def _logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def american(p: float) -> int | None:
    """Fair American odds for a probability, no margin."""
    if p is None or not (0.0 < p < 1.0):
        return None
    return int(round(-100.0 * p / (1.0 - p))) if p >= 0.5 else int(round(100.0 * (1.0 - p) / p))


class DurationPredictor:
    def __init__(self, models_dir: str):
        import xgboost as xgb
        self._xgb = xgb
        with open(os.path.join(models_dir, "duration_meta.json")) as fh:
            self.meta = json.load(fh)
        self.feats = self.meta["features"]
        self.heads = {}
        for name, spec in self.meta["heads"].items():
            b = xgb.Booster()
            b.load_model(os.path.join(models_dir, spec["file"]))
            self.heads[name] = b

    def _row(self, base_row: dict) -> np.ndarray:
        df = pd.DataFrame([base_row])
        if "division" not in df:
            df["division"] = np.nan
        df, _ = F.add(df, groups=("shape", "matchup", "rounds"))
        for c in ("ml_mismatch", "ml_fav", "ml_mismatch_x_rounds"):
            if c not in df:
                df[c] = np.nan
        if "ml_missing" not in df:
            df["ml_missing"] = 1.0
        return np.array([[df[f].iloc[0] if f in df else np.nan for f in self.feats]], float)

    def predict(self, base_row: dict, method_dec: float | None = None) -> dict:
        """
        ONE distribution, every market.

        There were three separate estimates of "goes the distance" in flight --
        a binary head, the bucket model's decision class, and the method
        model's -- and they disagreed by 2.5 to 3.0 points on average and up to
        17. Worse, the independently trained round-total heads violated
        P(over 1.5) >= P(over 2.5) >= P(distance) in 14% of fights, which is not
        a calibration wobble but an impossibility: a fight that reaches the horn
        has necessarily passed 12:30.

        So nothing is read from a separate head any more. One round
        distribution is built, and every market is a query against it:

          P(over 1.5)  = 1 - P(R1) - P(R2) * f2
          P(over 2.5)  = 1 - P(R1) - P(R2) - P(R3) * f3
          P(distance)  = P(decision)

        where f_k is the measured share of round-k finishes landing before the
        2:30 cut (0.43-0.47, not 0.50 -- finishes are back-loaded inside a
        round). Monotonicity then holds by construction, because every f is in
        [0, 1] and every bucket probability is non-negative.

        The decision mass itself is the logit-average of the three estimates,
        which measured better on walk-forward than any of them alone
        (ll 0.6663 vs 0.6669 / 0.6680 / 0.6669, AUC 0.6313 vs 0.6293 / 0.6272 /
        0.6301). The finish buckets keep the bucket model's shape, rescaled to
        the remaining mass.
        """
        X = self._xgb.DMatrix(self._row(base_row), feature_names=self.feats)
        sched = float(base_row.get("sched_rounds") or 3)
        key = str(float(sched))

        raw = self.heads["bucket"].predict(X)[0].astype(float)
        if sched <= 3:                      # R4-R5 is unreachable over three
            raw[2] += raw[3]; raw[3] = 0.0
        raw = raw / raw.sum()

        # --- the marginal: ensemble the estimates that exist for it
        est = [float(self.heads["dist"].predict(X)[0]), float(raw[4])]
        if method_dec is not None and 0.0 < method_dec < 1.0:
            est.append(float(method_dec))
        p_dec = _sigmoid(sum(_logit(e) for e in est) / len(est))

        # --- finish buckets keep their shape, rescaled to the remaining mass
        fin = raw[:4]
        fin = fin / fin.sum() * (1.0 - p_dec) if fin.sum() > 0 else fin
        bucket = list(fin) + [p_dec]

        labels = ["Round 1", "Round 2", "Round 3", "Rounds 4-5", "Decision"]
        ends = (self.meta.get("end_times") or {}).get(key) or [2.7, 7.85, 12.7, 19.9, sched*5]
        f = (self.meta.get("within_round_split") or {}).get(key) or [0.45]*5

        # --- every market derived from that one distribution
        p_o15 = 1.0 - bucket[0] - bucket[1]*f[1]
        p_o25 = 1.0 - bucket[0] - bucket[1] - bucket[2]*f[2]
        p_dist = bucket[4]
        p_o15, p_o25 = max(p_o15, p_o25), max(p_o25, p_dist)   # belt and braces

        markets = [
            {"key": "over_15", "label": "Over 1.5 rounds", "sublabel": "fight passes 7:30",
             "prob": p_o15},
            {"key": "under_15", "label": "Under 1.5 rounds", "sublabel": "ends before 7:30",
             "prob": 1 - p_o15},
            {"key": "over_25", "label": "Over 2.5 rounds", "sublabel": "fight passes 12:30",
             "prob": p_o25},
            {"key": "under_25", "label": "Under 2.5 rounds", "sublabel": "ends before 12:30",
             "prob": 1 - p_o25},
            {"key": "distance", "label": "Goes the distance", "sublabel": "reaches the final horn",
             "prob": p_dist},
            {"key": "finish", "label": "Ends inside the distance", "sublabel": "KO, TKO or submission",
             "prob": 1 - p_dist},
        ]
        for m in markets:
            m["fair_odds"] = american(m["prob"])

        exp_min = float(sum(b*e for b, e in zip(bucket, ends)))
        vis = [(l, b, e) for l, b, e in zip(labels, bucket, ends)
               if not (l == "Rounds 4-5" and sched <= 3)]
        mode_label, mode_p, _ = max(vis, key=lambda x: x[1])
        run, median_min = 0.0, ends[-1]
        for _, b, e in vis:
            run += b
            if run >= 0.5:
                median_min = e
                break

        return {
            "round_distribution": [{"label": l, "prob": float(b),
                                    "ends_at_minutes": float(e)} for l, b, e in vis],
            "markets": markets,
            "most_likely": {"label": mode_label, "prob": float(mode_p)},
            "median_minutes": float(median_min),
            "expected_minutes": exp_min,
            "expected_rounds": exp_min / 5.0,
            "scheduled_rounds": sched,
            "decision_prob": float(p_dec),
            "n_decision_estimates": len(est),
            "measured": self.meta.get("measured", {}),
            "note": "Every number here is read off one round distribution, so the "
                    "markets cannot contradict each other. Fair odds carry no "
                    "bookmaker margin, so a real line will always look worse — and "
                    "the most likely outcome is not the best bet, that depends on "
                    "the price. A 57% outcome at -200 loses; a 30% outcome at +300 "
                    "wins. The model has no measured edge over the market here.",
        }
