"""
Inference: two fighter states + a bout setup -> calibrated probability + SHAP.

The feature row is built by featurize.make_row -- the SAME function the training
pass uses. There is no second implementation to drift out of sync, which is the
bug class that previously left `elo_diff` silently NaN in production.

Model artifacts are xgb.json (XGBoost's own stable format) and linear.json
(plain numbers), so serving does not depend on a matching scikit-learn. SHAP
comes from XGBoost's built-in TreeSHAP.
"""
from __future__ import annotations
import json
import os

import numpy as np
import pandas as pd

import featurize as FZ

NAN = float("nan")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# The corner-symmetry classification is defined once in featurize.py, next to
# the code that builds the columns. Keeping a second copy here is exactly how
# three antisymmetric features (experience_certainty, momentum_x_youth,
# subs_vs_subdefence) ended up un-negated on both sides at once.
SYM_COLS = FZ.SYMMETRIC
ANTI_COLS = FZ.ANTISYM_EXTRA


def swap_row(row: dict) -> dict:
    """The serving twin of train.mirror: one row, corners exchanged."""
    m = dict(row)
    for c, v in row.items():
        if FZ.negates(c):
            m[c] = NAN if v != v else -v
    for x, y in FZ.PAIRED:
        if x in row and y in row:
            m[x], m[y] = row[y], row[x]
    return m


class LinearHalf:
    """SimpleImputer(median) -> StandardScaler -> LogisticRegression, from raw
    numbers. No sklearn needed at serving time."""

    def __init__(self, cfg: dict):
        self.fill = np.asarray(cfg["imputer_fill"], float)
        self.mean = np.asarray(cfg["scaler_mean"], float)
        self.scale = np.asarray(cfg["scaler_scale"], float)
        self.coef = np.asarray(cfg["coef"], float)
        self.intercept = float(cfg["intercept"])

    def z(self, X):
        return (np.where(np.isnan(X), self.fill, X) - self.mean) / self.scale

    def proba(self, X):
        return _sigmoid(self.z(X) @ self.coef + self.intercept)

    def contributions(self, X):
        return self.coef * self.z(X)


class Predictor:
    def __init__(self, models_dir: str):
        import xgboost as xgb
        with open(os.path.join(models_dir, "linear.json")) as fh:
            self.cfg = json.load(fh)
        with open(os.path.join(models_dir, "model_state.json")) as fh:
            self.state = json.load(fh)

        self.feats = self.cfg["features"]
        self.w = float(self.cfg["blend_w"])
        self.platt_a = float(self.cfg["platt_coef"])
        self.platt_b = float(self.cfg.get("platt_intercept", 0.0))
        self.linear = LinearHalf(self.cfg)
        self.booster = xgb.Booster()
        self.booster.load_model(os.path.join(models_dir, "xgb.json"))
        self.booster.feature_names = list(self.feats)
        self._xgb = xgb

        self.by_id = {f["id"]: f for f in self.state["fighters"]}
        self.dstat = self._rebuild_dstat(self.state["div_stats"])
        self.div_limits = {float(k): v for k, v in self.state["div_limits"].items()}
        self.load_method(models_dir)

    @staticmethod
    def _rebuild_dstat(ds: dict):
        if not ds:
            return None
        rows, idx = [], []
        for k, v in ds.items():
            idx.append(float(k))
            rows.append([v.get("height_mean"), v.get("height_std"),
                         v.get("reach_mean"), v.get("reach_std")])
        cols = pd.MultiIndex.from_tuples([("height_cm", "mean"), ("height_cm", "std"),
                                          ("reach_cm", "mean"), ("reach_cm", "std")])
        return pd.DataFrame(rows, index=idx, columns=cols).sort_index()

    @staticmethod
    def _bio(f: dict) -> dict:
        return {"height_cm": f.get("height_cm"), "reach_cm": f.get("reach_cm"),
                "listed_lbs": f.get("listed_lbs"), "stance": f.get("stance", "Unknown"),
                "dob": pd.Timestamp(f["dob"]) if f.get("dob") else pd.NaT}

    @staticmethod
    def _elo(f: dict) -> dict:
        s = f["state"]
        out = {}
        for t in FZ.ELO_TAGS:
            out[f"elo{t}"] = s.get(f"elo{t}")
            out[f"elo_peak{t}"] = s.get(f"elo_peak{t}")
            base, tr = s.get(f"elo{t}"), s.get(f"elo_trend{t}")
            out[f"elo_3ago{t}"] = (base - tr) if (base is not None and tr is not None) else None
        return out

    def build_row(self, A: dict, B: dict, ctx: dict) -> dict:
        c = dict(ctx)
        div = c.get("div_ordinal")
        if div is not None:
            c["div_limit"] = self.div_limits.get(float(div))
        c.setdefault("date", pd.Timestamp.today().strftime("%Y-%m-%d"))
        c.setdefault("promotion", "UFC")
        return FZ.make_row(A["state"], B["state"], self._bio(A), self._bio(B),
                           self._elo(A), self._elo(B), c, self.dstat,
                           A.get("div_counts", {}), B.get("div_counts", {}), (0, 0))

    def _matrix(self, rows):
        return np.array([[r.get(f, NAN) for f in self.feats] for r in rows], float)

    def _raw(self, X):
        px = self.booster.predict(self._xgb.DMatrix(X, feature_names=self.feats))
        if self.w >= 1.0:
            return px
        return self.w * px + (1 - self.w) * self.linear.proba(X)

    def predict(self, A: dict, B: dict, ctx: dict) -> dict:
        row = self.build_row(A, B, ctx)
        X, Xs = self._matrix([row]), self._matrix([swap_row(row)])
        p_uncal = float((self._raw(X)[0] + (1.0 - self._raw(Xs)[0])) / 2.0)
        p = float(_sigmoid(self.platt_a * _logit(p_uncal) + self.platt_b))
        return {"prob_a": p, "prob_b": 1.0 - p,
                "logit_uncalibrated": float(_logit(p_uncal)),
                "features": row, "shap": self.shap(X, Xs),
                "method": self.predict_method(A, B, ctx, row=row)}

    # ---- method of victory -------------------------------------------------
    #
    # A second booster over the SAME feature row, predicting six joint outcomes
    # (A/B x KO/SUB/DEC). Optional: if the artifacts are absent the API omits
    # the panel rather than failing to start.
    #
    # It is deliberately kept OUT of prob_a. Collapsing the six classes to two
    # gives a winner probability, but a worse one -- 62.1% accuracy on the
    # walk-forward against the winner model's 66%+. The winner model stays the
    # single source of truth for who wins; this only answers "how does it end".

    def load_method(self, models_dir: str) -> bool:
        meta_p = os.path.join(models_dir, "method_meta.json")
        model_p = os.path.join(models_dir, "method.json")
        if not (os.path.exists(meta_p) and os.path.exists(model_p)):
            self.method = None
            return False
        with open(meta_p) as fh:
            meta = json.load(fh)
        b = self._xgb.Booster()
        b.load_model(model_p)
        b.feature_names = list(meta["features"])
        self.method = {"booster": b, "meta": meta,
                       "swap": np.asarray(meta["swap"], int),
                       "temp": float(meta.get("temperature", 1.0))}
        return True

    def _method_raw(self, rows):
        m = self.method
        feats = m["meta"]["features"]
        X = np.array([[r.get(f, NAN) for f in feats] for r in rows], float)
        d = self._xgb.DMatrix(X, feature_names=feats)
        return np.asarray(m["booster"].predict(d)).reshape(len(rows), -1)

    def predict_method(self, A: dict, B: dict, ctx: dict, row: dict | None = None):
        """Symmetrised six-class probabilities, or None if not deployed."""
        if getattr(self, "method", None) is None:
            return None
        row = row if row is not None else self.build_row(A, B, ctx)
        m = self.method
        fwd = self._method_raw([row])[0]
        rev = self._method_raw([swap_row(row)])[0][m["swap"]]
        p = (fwd + rev) / 2.0
        t = m["temp"]
        if t != 1.0:
            p = np.clip(p, 1e-9, 1.0) ** t
        p = p / p.sum()
        c = m["meta"]["classes"]
        out = {c[i]: float(p[i]) for i in range(len(c))}
        out["ko"] = out["a_ko"] + out["b_ko"]
        out["sub"] = out["a_sub"] + out["b_sub"]
        out["dec"] = out["a_dec"] + out["b_dec"]
        out["finish"] = out["ko"] + out["sub"]
        return out

    def shap(self, X, Xs):
        """XGBoost's built-in TreeSHAP; the shap package's booster parser breaks
        on newer XGBoost releases, and this is the same algorithm."""
        def one(Xd, sign):
            d = self._xgb.DMatrix(Xd, feature_names=self.feats)
            sx = np.asarray(self.booster.predict(d, pred_contribs=True))[0][:-1]
            if self.w >= 1.0:
                return sign * sx
            return sign * (self.w * sx + (1 - self.w) * self.linear.contributions(Xd)[0])
        vals = (one(X, 1.0) + one(Xs, -1.0)) / 2.0
        return [{"feature": f, "value": float(X[0, i]), "shap": float(v)}
                for i, (f, v) in enumerate(zip(self.feats, vals))]
