"""
Six weighting problems, or one under-fit model?

The finish-axis screen found six independent linear corrections that pay out of
sample. There are two very different stories that produce that result:

  MIS-WEIGHTING  the model has the right capacity and has genuinely learned the
                 wrong loading on these six features. The fix is per-feature.

  UNDER-FITTING  the model is too small or too regularised to express what it
                 already has the features for, and a linear patch on ANY
                 reasonably informative direction recovers some of the
                 shortfall. The fix is one hyper-parameter change, and chasing
                 the six features individually would be chasing a symptom.

They are distinguishable: give the model more capacity, re-run the whole
walk-forward, and re-measure how much the six corrections still recover. If the
recoverable gain collapses, it was under-fitting. If it survives intact, the
loadings really are wrong.

The deployed method params are max_depth 4, lr 0.03, min_child_weight 60 -- on
a 6-class problem with ~8.5k fights, that is a conservative setting, and
min_child_weight 60 on six classes means a leaf needs 60 weighted rows to split
when a whole class holds only 18% of them. Under-fitting is the live
hypothesis, not a strawman.

usage: python3 audit_method_capacity.py
"""
from __future__ import annotations
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as AL
import method as M

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
STATE = "/tmp/method_capacity.json"

SIX = ["is_womens", "kd_per15_sum", "layoff_days_diff", "elo_grp_diff",
       "td_def_sum", "ko_pressure_x_rounds"]

CONFIGS = {
    "deployed":   dict(max_depth=4, learning_rate=0.03, min_child_weight=60,
                       subsample=0.8, colsample_bytree=0.6, reg_lambda=10.0,
                       reg_alpha=1.0, gamma=0.5),
    "mcw20":      dict(max_depth=4, learning_rate=0.03, min_child_weight=20,
                       subsample=0.8, colsample_bytree=0.6, reg_lambda=10.0,
                       reg_alpha=1.0, gamma=0.5),
    "deep6_mcw20": dict(max_depth=6, learning_rate=0.03, min_child_weight=20,
                        subsample=0.8, colsample_bytree=0.6, reg_lambda=10.0,
                        reg_alpha=1.0, gamma=0.5),
    "slow_lr015": dict(max_depth=5, learning_rate=0.015, min_child_weight=30,
                       subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0,
                       reg_alpha=0.5, gamma=0.0),
}


def wf(X, feats, params, seed=7, start_year=2015):
    out = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        m = M.fit(tr, va, feats, params=params, seed=seed, n_estimators=4000)
        t = M.tune_temperature(M.predict(m, va, feats), va.mlab.values)
        p = M.predict(m, te, feats, temp=t)
        d = pd.DataFrame(p, columns=M.CLASSES)
        d["year"], d["mlab"] = yr, te.mlab.values
        for f in SIX:
            if f in te.columns:
                d[f] = te[f].values
        out.append(d)
    return pd.concat(out, ignore_index=True)


def nll_of(logp, add, y3):
    z = logp + add
    z = z - z.max(1, keepdims=True)
    e = np.exp(z); e /= e.sum(1, keepdims=True)
    return -np.log(np.clip(e[np.arange(len(y3)), y3], 1e-12, None)).mean(), e


def fit_cols(logp, Dm, y3):
    d = Dm.shape[1]

    def f(th):
        add = np.zeros((len(y3), 3))
        add[:, 0] = Dm @ th[:d]
        add[:, 1] = Dm @ th[d:]
        return nll_of(logp, add, y3)[0]
    return minimize(f, np.zeros(2 * d), method="L-BFGS-B").x


def apply_cols(logp, Dm, th):
    d = Dm.shape[1]
    add = np.zeros((len(logp), 3))
    add[:, 0] = Dm @ th[:d]
    add[:, 1] = Dm @ th[d:]
    return nll_of(logp, add, np.zeros(len(logp), int))[1]


def recoverable(P, cols):
    """LOYO gain still available from the six corrections, over a LOYO
    intercept."""
    P3 = np.column_stack([P.a_ko + P.b_ko, P.a_sub + P.b_sub, P.a_dec + P.b_dec])
    P3 = P3 / P3.sum(1, keepdims=True)
    y3 = (P.mlab.values % 3).astype(int)
    logp = np.log(np.clip(P3, 1e-12, 1))
    years = P.year.values
    n = len(P)
    ones = np.ones((n, 1))
    S = []
    for f in cols:
        s, _ = AL.moderator(f, P[f].values.astype(float))
        S.append(s)
    full = np.column_stack([ones] + S)

    def loyo(Dm):
        out = np.empty((n, 3))
        for yr in np.unique(years):
            m = years == yr
            th = fit_cols(logp[~m], Dm[~m], y3[~m])
            out[m] = apply_cols(logp[m], Dm[m], th)
        return float(log_loss(y3, out, labels=[0, 1, 2]))
    raw = float(log_loss(y3, P3, labels=[0, 1, 2]))
    return raw, loyo(ones), loyo(full)


def main():
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    X = M.load(2010)
    feats = [f for f in meta["features"] if f in X.columns]
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    print(f"method capacity test: {len(X)} fights, {len(feats)} features\n")
    print(f"{'config':13s} {'raw 3cls':>9s} {'+LOYO int':>10s} {'+the six':>9s} "
          f"{'recoverable':>12s}")
    for name, params in CONFIGS.items():
        if name not in state:
            t0 = time.time()
            P = wf(X, feats, params)
            raw, r0, r1 = recoverable(P, SIX)
            state[name] = dict(raw=raw, ref=r0, full=r1, secs=time.time() - t0)
            json.dump(state, open(STATE, "w"), indent=1)
        s = state[name]
        print(f"{name:13s} {s['raw']:9.5f} {s['ref']:10.5f} {s['full']:9.5f} "
              f"{s['full']-s['ref']:+12.5f}", flush=True)

    d = state["deployed"]
    print("\n  'recoverable' is what the six linear corrections still buy, "
          "leave-one-year-out.")
    print("  If a bigger model shrinks it toward zero, the finding was "
          "under-fitting.")
    print("  If it stays put while raw log loss improves, the loadings really "
          "are wrong.")
    best = min(state, key=lambda k: state[k]["raw"])
    print(f"\n  best raw 3-class log loss: {best} at {state[best]['raw']:.5f} "
          f"vs deployed {d['raw']:.5f} ({state[best]['raw']-d['raw']:+.5f})")
    print(f"  recoverable gain went {d['full']-d['ref']:+.5f} (deployed) -> "
          f"{state[best]['full']-state[best]['ref']:+.5f} ({best})")


if __name__ == "__main__":
    main()
