"""
Are the method model's finish-axis findings real?

The screen flagged a lot of them, and a screen that flags a lot is exactly the
screen you should distrust first. Two confounds would produce this pattern
without any feature being mis-weighted:

  A GLOBAL MISCALIBRATION of the KO/SUB/DEC mix. If the model's overall finish
  rate is off, any feature is free to soak up the constant. Centring the
  moderators protects against the first-order version of this, but not against
  a drifting one.

  YEAR DRIFT. The method model's tuned temperature swings from 0.85 to 1.15
  across the walk-forward, which says its sharpness is not stable year to year.
  Any feature with a time trend -- is_womens and div_ordinal both have one, the
  women's divisions arrived partway through the sample -- can pick that up and
  present it as a feature effect.

So every test is refitted three ways: bare, with a global intercept on the KO
and SUB log-odds in the null, and with a full set of per-year intercepts in the
null. A finding that survives all three is about the feature. One that dies at
step two or three was about the calibration.

Then the test that does not care what any of us think: leave-one-year-out log
loss. Fit the correction on the other years, apply it to the held-out one. If
it does not pay there, it is not a finding.

usage: python3 audit_method_verify.py [--top 25]
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as AL

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def softmax_nll(logp, add, y3):
    z = logp + add
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    e /= e.sum(1, keepdims=True)
    return -np.log(np.clip(e[np.arange(len(y3)), y3], 1e-12, None)).mean(), e


def make_add(n, cols):
    """cols: list of (design_vector, ) -> builds the (n,3) additive term from a
    flat parameter vector with 2 params per design column (KO and SUB)."""
    def build(theta):
        add = np.zeros((n, 3))
        for j, d in enumerate(cols):
            add[:, 0] += theta[2 * j] * d
            add[:, 1] += theta[2 * j + 1] * d
        return add
    return build


def fit(logp, cols, y3):
    n = len(y3)
    build = make_add(n, cols)
    f = lambda th: softmax_nll(logp, build(th), y3)[0]
    r = minimize(f, np.zeros(2 * len(cols)), method="L-BFGS-B")
    return r.x, float(r.fun)


def main():
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 25
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    W = pd.read_csv(os.path.join(CLEAN, "wf_audit_method.csv"), parse_dates=["date"])
    feats = [f for f in meta["features"] if f in W.columns]

    P3 = np.column_stack([W.a_ko + W.b_ko, W.a_sub + W.b_sub, W.a_dec + W.b_dec])
    P3 = P3 / P3.sum(1, keepdims=True)
    y3 = (W.mlab.values % 3).astype(int)
    logp = np.log(np.clip(P3, 1e-12, 1))
    n = len(W)
    years = np.unique(W.year.values)
    base, _ = softmax_nll(logp, np.zeros((n, 3)), y3)

    ones = np.ones(n)
    th_g, nll_g = fit(logp, [ones], y3)
    ydes = [(W.year.values == yr).astype(float) for yr in years]
    th_y, nll_y = fit(logp, ydes, y3)

    print(f"method finish axis: {n} fights, {len(years)} years, "
          f"3-class log loss {base:.5f}")
    print(f"  + global intercept      -> {nll_g:.5f} ({nll_g-base:+.5f})  "
          f"k_ko {th_g[0]:+.4f} k_sub {th_g[1]:+.4f}")
    print(f"  + per-year intercepts   -> {nll_y:.5f} ({nll_y-base:+.5f})  "
          f"{2*len(years)} params")
    print("  (both are in-sample fits of a nuisance term; the point is how "
          "much room\n   they leave, not that they help)\n")

    S = pd.read_csv(os.path.join(CLEAN, "audit_screen_method.csv"))
    S = S[(S.axis == "finish")].sort_values("p").head(top)

    print(f"{'feature':26s} {'p_bare':>9s} {'p|global':>9s} {'p|year':>9s} "
          f"{'LOYO dll':>9s}  verdict")
    rows = []
    for _, r in S.iterrows():
        f = r.feature
        s, _ = AL.moderator(f, W[f].values.astype(float))
        if np.nanstd(s) == 0:
            continue
        _, nll_f = fit(logp, [s], y3)
        p_bare = stats.chi2.sf(max(2 * n * (base - nll_f), 0), 2)
        _, nll_gf = fit(logp, [ones, s], y3)
        p_glob = stats.chi2.sf(max(2 * n * (nll_g - nll_gf), 0), 2)
        _, nll_yf = fit(logp, ydes + [s], y3)
        p_year = stats.chi2.sf(max(2 * n * (nll_y - nll_yf), 0), 2)

        # leave-one-year-out: intercept + feature fitted on the other years
        oof = P3.copy()
        for yr in years:
            m = W.year.values == yr
            th, _ = fit(logp[~m], [ones[~m], s[~m]], y3[~m])
            add = np.zeros((int(m.sum()), 3))
            add[:, 0] = th[0] * 1.0 + th[2] * s[m]
            add[:, 1] = th[1] * 1.0 + th[3] * s[m]
            z = logp[m] + add
            z = z - z.max(1, keepdims=True)
            e = np.exp(z); e /= e.sum(1, keepdims=True)
            oof[m] = e
        # the honest comparison is against the same intercept-only correction,
        # also fitted leave-one-year-out -- otherwise the feature gets credit
        # for the recalibration it rides in on
        oof0 = P3.copy()
        for yr in years:
            m = W.year.values == yr
            th, _ = fit(logp[~m], [ones[~m]], y3[~m])
            add = np.zeros((int(m.sum()), 3))
            add[:, 0], add[:, 1] = th[0], th[1]
            z = logp[m] + add
            z = z - z.max(1, keepdims=True)
            e = np.exp(z); e /= e.sum(1, keepdims=True)
            oof0[m] = e
        d = (log_loss(y3, oof, labels=[0, 1, 2]) -
             log_loss(y3, oof0, labels=[0, 1, 2]))

        verdict = ("survives" if (p_year < 0.05 and d < 0) else
                   "calibration" if p_year > 0.05 else
                   "no OOS gain")
        rows.append(dict(feature=f, p_bare=p_bare, p_global=p_glob,
                         p_year=p_year, loyo=d, verdict=verdict))
        print(f"{f:26s} {p_bare:9.6f} {p_glob:9.6f} {p_year:9.6f} "
              f"{d:+9.5f}  {verdict}")

    R = pd.DataFrame(rows)
    rej, qv = AL.benjamini_hochberg(R.p_year.values, q=0.10)
    R["q_year"], R["flag_year"] = qv, rej
    R.to_csv(os.path.join(CLEAN, "audit_method_verify.csv"), index=False)
    print(f"\n  of the {len(R)} tested: "
          f"{int((R.verdict=='survives').sum())} survive year effects AND pay "
          f"out of sample,\n  {int((R.verdict=='calibration').sum())} were "
          f"calibration drift, "
          f"{int((R.verdict=='no OOS gain').sum())} do not pay out of sample")
    print("\n  LOYO total if every survivor is applied together:")
    surv = R[R.verdict == "survives"].feature.tolist()
    print(f"    {surv}")


if __name__ == "__main__":
    main()
