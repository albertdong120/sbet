"""
Convert the trained stack into version-independent artifacts.

WHY THIS EXISTS
---------------
A pickled scikit-learn estimator is only loadable by a compatible scikit-learn.
Ship one and the first person to install a different version gets

    AttributeError: 'LogisticRegression' object has no attribute 'multi_class'

...which is exactly what happened. Pinning exact versions in requirements.txt
papers over it until someone is on a different OS or Python.

So the serving artifacts are plain, documented formats instead:

  xgb.json     XGBoost's own stable JSON model format
  linear.json  the logistic half as raw numbers -- imputer medians, scaler
               mean/scale, coefficients, intercept -- plus the blend weight and
               the Platt coefficient

The API then needs xgboost and numpy, and no scikit-learn at all. Everything the
logistic half does is three lines of arithmetic, reimplemented in infer.py.
"""
from __future__ import annotations
import json, os, pickle
import numpy as np

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "api", "models")


def main():
    with open(os.path.join(OUT, "stack.pkl"), "rb") as fh:
        blob = pickle.load(fh)
    S, feats = blob["stack"], blob["feats"]

    # IMPORTANT: the sklearn wrapper stops at best_iteration when predicting,
    # but get_booster() hands back EVERY tree it built, including the ones after
    # early stopping said to stop. Save those and the served model quietly
    # disagrees with the one you validated -- in testing, 69.8% became 73.1% for
    # the same matchup. Slice to the best iteration so the artifact is the model
    # that was actually measured.
    booster = S["xgb"].get_booster()
    best = getattr(S["xgb"], "best_iteration", None)
    if best is not None:
        booster = booster[0:int(best) + 1]
        print(f"  sliced booster to best_iteration={best} "
              f"({int(best) + 1} of {S['xgb'].n_estimators} trees)")
    booster.save_model(os.path.join(OUT, "xgb.json"))

    imp = S["lr"].named_steps["simpleimputer"]
    sc = S["lr"].named_steps["standardscaler"]
    lr = S["lr"].named_steps["logisticregression"]
    cal = S["cal"]

    payload = {
        "features": list(feats),
        "imputer_fill": [float(v) for v in imp.statistics_],
        "scaler_mean": [float(v) for v in sc.mean_],
        "scaler_scale": [float(v) for v in sc.scale_],
        "coef": [float(v) for v in lr.coef_[0]],
        "intercept": float(lr.intercept_[0]),
        "blend_w": float(S["w"]),
        "platt_coef": float(cal.coef_[0][0]),
        "platt_intercept": float(getattr(cal, "intercept_", np.zeros(1))[0])
        if cal.fit_intercept else 0.0,
        "min_year": blob["min_year"],
        "params": blob["params"],
    }
    with open(os.path.join(OUT, "linear.json"), "w") as fh:
        json.dump(payload, fh)
    print(f"wrote xgb.json ({os.path.getsize(os.path.join(OUT,'xgb.json')):,} bytes)"
          f" and linear.json ({len(feats)} features, blend_w={payload['blend_w']:.2f},"
          f" platt={payload['platt_coef']:.4f})")


if __name__ == "__main__":
    main()
