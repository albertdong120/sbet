"""
How many distinct things is the method model missing on the finish axis, and
how much is it worth?

Seventeen features each pay individually, but kd_per15_sum, r1_finish_rate_sum,
ko_pressure_x_rounds and dec_rate_sum are four descriptions of "these two men
finish fights", so counting them as four findings would be counting one finding
four times. Forward stepwise selection, scored leave-one-year-out at every
step, answers the question properly: keep adding the correction that most
improves OUT-OF-SAMPLE log loss until nothing does.

Everything is measured against a leave-one-year-out intercept-only correction,
so no feature gets credit for the recalibration it rides in on.

usage: python3 audit_method_joint.py [--max 10]
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as AL

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def nll_of(logp, add, y3):
    z = logp + add
    z = z - z.max(1, keepdims=True)
    e = np.exp(z); e /= e.sum(1, keepdims=True)
    return -np.log(np.clip(e[np.arange(len(y3)), y3], 1e-12, None)).mean(), e


def fit_cols(logp, Dm, y3):
    """Dm is (n, d) design; 2 params per column (KO and SUB)."""
    d = Dm.shape[1]

    def f(th):
        add = np.zeros((len(y3), 3))
        add[:, 0] = Dm @ th[:d]
        add[:, 1] = Dm @ th[d:]
        return nll_of(logp, add, y3)[0]
    r = minimize(f, np.zeros(2 * d), method="L-BFGS-B")
    return r.x


def apply_cols(logp, Dm, th):
    d = Dm.shape[1]
    add = np.zeros((len(logp), 3))
    add[:, 0] = Dm @ th[:d]
    add[:, 1] = Dm @ th[d:]
    z = logp + add
    z = z - z.max(1, keepdims=True)
    e = np.exp(z); e /= e.sum(1, keepdims=True)
    return e


def loyo(logp, Dm, y3, years, yv):
    out = np.empty((len(y3), 3))
    for yr in np.unique(years):
        m = years == yr
        th = fit_cols(logp[~m], Dm[~m], y3[~m])
        out[m] = apply_cols(logp[m], Dm[m], th)
    return float(log_loss(y3, out, labels=[0, 1, 2]))


def main():
    maxk = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 10
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    src = ([a for a in sys.argv[1:] if not a.startswith("--")] or
           [os.path.join(CLEAN, "wf_audit_method.csv")])[0]
    W = pd.read_csv(src, parse_dates=["date"])
    feats = [f for f in meta["features"] if f in W.columns]
    P3 = np.column_stack([W.a_ko + W.b_ko, W.a_sub + W.b_sub, W.a_dec + W.b_dec])
    P3 = P3 / P3.sum(1, keepdims=True)
    y3 = (W.mlab.values % 3).astype(int)
    logp = np.log(np.clip(P3, 1e-12, 1))
    years = W.year.values
    n = len(W)

    # restrict the candidate pool to what the verify pass already cleared:
    # scanning all 61 at every step costs an hour and can only add features
    # that a single-feature test already said were noise.
    try:
        V = pd.read_csv(os.path.join(CLEAN, "audit_method_verify.csv"))
        pool = V[V.verdict == "survives"].feature.tolist()
    except Exception:
        pool = feats
    S = {}
    for f in pool:
        if f not in W.columns:
            continue
        s, _ = AL.moderator(f, W[f].values.astype(float))
        if np.nanstd(s) > 0:
            S[f] = s

    ones = np.ones((n, 1))
    base_ll = float(log_loss(y3, P3, labels=[0, 1, 2]))
    ref = loyo(logp, ones, y3, years, None)
    print(f"method finish axis, {n} fights, {len(S)} candidate features")
    print(f"  raw model                     {base_ll:.5f}")
    print(f"  + LOYO intercept (reference)  {ref:.5f} ({ref-base_ll:+.5f})\n")

    chosen, cur = [], ref
    print(f"{'step':>4s} {'feature':26s} {'LOYO ll':>9s} {'gain':>9s} "
          f"{'cumulative':>11s}")
    for step in range(maxk):
        best = (None, cur)
        for f in S:
            if f in chosen:
                continue
            Dm = np.column_stack([ones] + [S[c] for c in chosen + [f]])
            v = loyo(logp, Dm, y3, years, None)
            if v < best[1]:
                best = (f, v)
        if best[0] is None:
            print(f"  stop: nothing improves out-of-sample log loss further")
            break
        chosen.append(best[0])
        print(f"{step+1:4d} {best[0]:26s} {best[1]:9.5f} "
              f"{best[1]-cur:+9.5f} {best[1]-ref:+11.5f}", flush=True)
        cur = best[0] and best[1]

    print(f"\n  {len(chosen)} corrections, total LOYO gain {cur-ref:+.5f} "
          f"on a base of {base_ll:.5f}")
    print(f"  that is {100*(ref-cur)/base_ll:.2f}% of the method model's log loss")
    print(f"  selected: {chosen}")

    # for scale: what the method model beats, and what the market scores
    print("\n  for scale, from the README: the method model's 6-class log loss "
          "is 1.610\n  against a 1.703 base rate and the prop market's 1.543. "
          "On this 3-class\n  collapse the same comparison is what the numbers "
          "above sit inside.")


if __name__ == "__main__":
    main()
