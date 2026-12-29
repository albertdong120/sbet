"""
Most of the winner model's features do not earn their place. Does removing them
help?

Leave-one-feature-out over the whole walk-forward says 28 of 55 features have
NEGATIVE damage -- the model scores better without them. Individually those
numbers sit inside seed noise, but 28 of 55 on one side of zero is not seed
noise, and it agrees with what the README already says about group ablation:
two families matter and the rest is redundancy.

The obvious next move -- drop everything with negative damage and re-score --
is also the obvious way to fool yourself. Those damages were measured on the
same 2018-2026 walk-forward you would then evaluate the pruned model on, so the
pruning is fitted to the test set and the improvement is guaranteed whether or
not it is real.

So this does it honestly:

  SELECT   leave-one-feature-out damage computed on the EARLY walk-forward
           years only (2018-2022).
  EVALUATE the pruned model on the LATE years (2023-2026), which the selection
           never saw, across several seeds.

A pruned set that helps on years it was not chosen on is a real finding. One
that only helps on the years that chose it is arithmetic.

usage:
  python3 audit_prune.py lofo      # per-year leave-one-out (slow, resumable)
  python3 audit_prune.py evaluate  # honest split selection + scoring
"""
from __future__ import annotations
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
STATE = "/tmp/prune_lofo_peryear.json"
SELECT_MAX_YEAR = 2022


def wf_peryear(X, feats, params, seed, start_year=2018):
    out = {}
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = F.fit_stack(tr, va, feats, params, seed=seed)
        p = F.stack_predict(S, te)
        y = te.y.values
        y2 = np.concatenate([y, 1 - y]); p2 = np.concatenate([p, 1 - p])
        out[str(yr)] = dict(ll=float(log_loss(y2, np.clip(p2, 1e-9, 1 - 1e-9))),
                            n=int(len(y)))
    return out


def agg(d, lo=None, hi=None):
    """Sample-weighted log loss over a year range."""
    num = den = 0.0
    for yr, v in d.items():
        y = int(yr)
        if lo is not None and y < lo:
            continue
        if hi is not None and y > hi:
            continue
        num += v["ll"] * v["n"]; den += v["n"]
    return num / den if den else float("nan")


def do_lofo():
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    X = T.load(2010)
    feats = [f for f in rep["features"] if f in X.columns]
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    print(f"per-year LOFO: {len(feats)} features, {len(state)} done", flush=True)
    if "__FULL__" not in state:
        state["__FULL__"] = wf_peryear(X, feats, rep["params"], 7)
        json.dump(state, open(STATE, "w"), indent=1)
    for i, f in enumerate(feats):
        if f in state:
            continue
        t0 = time.time()
        state[f] = wf_peryear(X, [c for c in feats if c != f], rep["params"], 7)
        json.dump(state, open(STATE, "w"), indent=1)
        print(f"  [{i+1}/{len(feats)}] {f:30s} early "
              f"{agg(state[f], hi=SELECT_MAX_YEAR)-agg(state['__FULL__'], hi=SELECT_MAX_YEAR):+.5f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)


def do_evaluate():
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    X = T.load(2010)
    feats = [f for f in rep["features"] if f in X.columns]
    state = json.load(open(STATE))
    full = state["__FULL__"]
    dmg = {f: agg(v, hi=SELECT_MAX_YEAR) - agg(full, hi=SELECT_MAX_YEAR)
           for f, v in state.items() if f != "__FULL__"}
    D = pd.Series(dmg).sort_values(ascending=False)
    print(f"selection window: walk-forward years <= {SELECT_MAX_YEAR}")
    print(f"  {int((D <= 0).sum())} of {len(D)} features have damage <= 0 there")
    print(f"  top 5 by damage: "
          + ", ".join(f"{k} {v:+.5f}" for k, v in D.head(5).items()))

    sets = {
        "all 55 (deployed)": feats,
        "drop damage < 0": [f for f in feats if dmg.get(f, 0) >= 0],
        "drop damage < -0.0002": [f for f in feats if dmg.get(f, 0) >= -0.0002],
        "keep damage > +0.0001": [f for f in feats if dmg.get(f, 0) > 0.0001],
        "keep top 10": list(D.head(10).index),
        "keep top 3": list(D.head(3).index),
    }
    res = {}
    path = "/tmp/prune_eval.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name, fs in sets.items():
        for seed in (7, 13, 29):
            key = f"{name}|{seed}"
            if key in res:
                continue
            res[key] = wf_peryear(X, fs, rep["params"], seed)
            json.dump(res, open(path, "w"), indent=1)
            print(f"  ran {key} ({len(fs)} feats)", flush=True)

    print(f"\n=== evaluated on {SELECT_MAX_YEAR+1}+ , which the selection never "
          "saw ===")
    print(f"{'feature set':24s} {'n':>4s} {'early ll':>9s} {'LATE ll':>9s} "
          f"{'vs deployed':>12s}  seeds")
    ctrl_late = np.mean([agg(res[f"all 55 (deployed)|{s}"], lo=SELECT_MAX_YEAR+1)
                         for s in (7, 13, 29)])
    for name, fs in sets.items():
        e = [agg(res[f"{name}|{s}"], hi=SELECT_MAX_YEAR) for s in (7, 13, 29)]
        l = [agg(res[f"{name}|{s}"], lo=SELECT_MAX_YEAR+1) for s in (7, 13, 29)]
        print(f"{name:24s} {len(fs):4d} {np.mean(e):9.5f} {np.mean(l):9.5f} "
              f"{np.mean(l)-ctrl_late:+12.5f}  "
              f"[{min(l):.5f}-{max(l):.5f}]")
    print("\n  'early' is in the selection window and is expected to look good "
          "for the\n  pruned sets whether or not pruning works. 'LATE' is the "
          "number that counts.")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "lofo"
    (do_lofo if what == "lofo" else do_evaluate)()
