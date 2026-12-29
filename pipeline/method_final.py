"""
Fit and persist the production method-of-victory model.

Ships as three files next to the winner model:

  method.json        the XGBoost booster, sliced to its best iteration
  method_meta.json   feature list, temperature, class order

The temperature is one scalar fitted on the validation window. Unlike the
winner model's Platt step it needs no symmetry surgery, because temperature
scaling is applied to all six classes at once and so commutes with the label
permutation -- mirroring the input permutes the output the same way whatever
the temperature is.

SCOPE: this model is a PREDICTION feature, not a betting signal. It is well
calibrated on how a fight ends (see method_eval.py) but it loses money against
the prop market on every clean season. The API exposes it as probabilities and
explicitly does not emit prop EV.
"""
from __future__ import annotations
import json, os, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import xgboost as xgb

warnings.filterwarnings("ignore")
import train as T
import method as M

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "api", "models")
CLEAN = os.path.join(HERE, "..", "data", "clean")


def production_features() -> list[str]:
    """The winner model's selected features.

    They were selected on a much larger effective sample (binary, not 6-class),
    so as a starting ranking they are more reliable than anything a 6-class
    permutation run would produce on its own.
    """
    with open(os.path.join(OUT, "linear.json")) as fh:
        return list(json.load(fh)["features"])


# Columns the WINNER model has no use for but the method model needs. They are
# symmetric -- sums and products across both corners -- because "does this fight
# reach the judges" is a property of the pairing, not of either fighter, and a
# difference cannot express "both men hit hard".
#
# `extra_rounds` and the _x_rounds terms are what makes a five-rounder look
# different from a three-rounder. Distance moves the outcome mix by roughly ten
# points (49% decisions over three rounds, 40% over five, 37% for non-title
# five-rounders); it does not reliably move who wins.
def method_extras(cols) -> list[str]:
    keep = []
    for c in cols:
        if c.endswith("_sum") or c.endswith("_x_rounds") or c.endswith("_pressure"):
            keep.append(c)
        elif c in ("sched_rounds", "extra_rounds", "max_minutes",
                   "div_ordinal", "is_womens"):
            keep.append(c)
    return keep


# Never selected away.
#
# Selection is a validation-score contest, and on 902 validation fights the
# distance main effect loses that contest to whatever noise ranks above it. The
# first run kept only `ko_pressure_x_rounds` -- an interaction with no main
# effect -- and the result was a model that could not see distance at all
# whenever the other factor was near zero. O'Malley vs Dvalishvili returned
# byte-identical probabilities at three and five rounds, because Dvalishvili
# has never been knocked out, so his KO-pressure term is ~0 and 0 x rounds is 0
# either way.
#
# That ten extra minutes produce more finishes is not a hypothesis this sample
# needs to re-derive; it is arithmetic about how long the fight is. So the main
# effect is pinned, the same way monotone constraints pin directions we are
# already sure of, and only the interactions have to earn their place.
REQUIRED = ["extra_rounds"]


def select(tr, va, base, extras, verbose=True) -> list[str]:
    """Rank the combined pool on validation, then sweep the cut-off.

    The winner model's own selection would never keep these columns -- they say
    nothing about who wins -- so the method model has to choose for itself.
    """
    import ablate as A
    pool = list(dict.fromkeys(base + extras))
    m = M.fit(tr, va, pool)
    lab = list(range(6))
    rng = np.random.default_rng(7)
    Xv = pd.concat([va, M.mirror(va, pool)], ignore_index=True)
    yv = Xv.mlab.values
    ref = log_loss(yv, m.predict_proba(Xv[pool]), labels=lab)
    imp = []
    for c in pool:
        d = Xv.copy()
        d[c] = rng.permutation(d[c].values)
        imp.append((c, log_loss(yv, m.predict_proba(d[pool]), labels=lab) - ref))
    order = [c for c, _ in sorted(imp, key=lambda t: -t[1])]

    req = [c for c in REQUIRED if c in pool]
    best, best_ll = pool, np.inf
    for k in (30, 40, 50, 60, 70, len(order)):
        fs = list(dict.fromkeys(req + order[:k]))
        mm = M.fit(tr, va, fs)
        ll = log_loss(va.mlab, M.predict(mm, va, fs), labels=lab)
        if verbose:
            rank = [order.index(c) for c in req]
            print(f"  k={k:3d}  val mlogloss {ll:.5f}"
                  f"{'   (+pinned)' if max(rank, default=0) >= k else ''}")
        if ll < best_ll:
            best_ll, best = ll, fs
    kept = [c for c in best if c in extras]
    if verbose:
        print(f"  keeping {len(best)} of {len(pool)}; "
              f"{len(kept)} are method-specific: {', '.join(kept[:8])}"
              f"{' ...' if len(kept) > 8 else ''}")
        print(f"  distance features: "
              f"{[c for c in best if c in ('sched_rounds','extra_rounds','max_minutes') or c.endswith('_x_rounds')]}")
    return best


def main():
    X = M.load(2010)
    base = production_features()
    missing = [f for f in base if f not in X.columns]
    if missing:
        raise SystemExit(f"feature table is missing {len(missing)} columns: {missing[:5]}")

    tr, va, te = T.chrono_split(X)
    extras = method_extras(T.feature_cols(X))
    print(f"pool {len(base)} winner features + {len(extras)} method-specific | "
          f"train {len(tr)} val {len(va)} test {len(te)}")
    feats = select(tr, va, base, extras)

    m = M.fit(tr, va, feats)
    best = int(getattr(m, "best_iteration", m.n_estimators - 1))
    temp = M.tune_temperature(M.predict(m, va, feats), va.mlab.values)
    print(f"  best_iteration={best}  temperature={temp:.2f}")

    lab = list(range(6))
    for name, d in (("val", va), ("test", te)):
        p = M.predict(m, d, feats, temp=temp)
        prior = np.tile(np.bincount(tr.mlab, minlength=6) / len(tr), (len(d), 1))
        print(f"  {name:>4}  n={len(d):>5}  mlogloss {log_loss(d.mlab, p, labels=lab):.5f}"
              f"   base rate {log_loss(d.mlab, prior, labels=lab):.5f}"
              f"   top1 {(p.argmax(1) == d.mlab.values).mean():.4f}")

    # Symmetry check: swapping corners must permute the output exactly.
    p1 = M.predict(m, te.head(200), feats, temp=temp)
    p2 = M.predict(m, M.mirror(te.head(200), feats), feats, temp=temp)[:, M.SWAP]
    print(f"  corner symmetry: max |p(A,B) - swap(p(B,A))| = {np.abs(p1 - p2).max():.2e}")

    # Ship the validated recipe refitted on every fight -- see final.refit_all.
    # Features, tree count and temperature stay as validation chose them.
    Xm = pd.concat([X, M.mirror(X, feats)], ignore_index=True)
    ship = xgb.XGBClassifier(n_estimators=best + 1, objective="multi:softprob",
                             num_class=6, eval_metric="mlogloss", tree_method="hist",
                             random_state=7, **M.PARAMS)
    ship.fit(Xm[feats], Xm.mlab, verbose=False)
    fit_through = str(X.date.max().date())
    print(f"  refitted on all {len(X):,} fights through {fit_through}")
    booster = ship.get_booster()
    os.makedirs(OUT, exist_ok=True)
    booster.save_model(os.path.join(OUT, "method.json"))
    json.dump({"features": feats, "classes": M.CLASSES, "swap": M.SWAP.tolist(),
               "temperature": float(temp), "best_iteration": best,
               "params": M.PARAMS, "min_year": 2010,
               "fit_through": fit_through, "n_fit": int(len(X)),
               "note": "prediction feature only -- not a betting signal"},
              open(os.path.join(OUT, "method_meta.json"), "w"), indent=1)
    print(f"\nwrote method.json ({os.path.getsize(os.path.join(OUT,'method.json')):,} bytes)"
          f" + method_meta.json")


if __name__ == "__main__":
    main()
