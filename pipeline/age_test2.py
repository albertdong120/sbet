"""
Part 2 of the age audit: is the age gap over-weighted SOMEWHERE?

Part 1 asked whether the model's age loading is too big on average and found
it is not. That is a single number, and a single number can hide a real defect:
a model that applies one flat age slope everywhere is over-weighted in the
region where age does not matter and under-weighted where it does. Five years
between a 24 and a 29 year old is not five years between a 33 and a 38 year
old, and if the model treats them alike it is wrong in both directions at once
while looking right on average.

  F. slope by age band     -- refit the correction k separately inside bands of
                              age_max (the older fighter's age). k > 0 inside a
                              band means the model is too high on the younger
                              man THERE.
  G. slope by other cuts   -- same, split by Elo gap, division and sex, to see
                              whether the loading is misapplied anywhere else.
  H. shape of the response -- the model's own age response curve against the
                              empirical one, both as log-odds per year.
  I. does an interaction pay? -- fit age_diff x (age_max centred) as a second
                              correction term, leave-one-year-out. If the flat
                              slope is the defect, this is what fixes it.

usage: python3 age_test2.py [wf_preds.csv]
"""
from __future__ import annotations
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
from scipy.optimize import minimize_scalar, minimize
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
from age_test import logit, sig, mirrored, fit_k


def band_table(D, by, edges, label, labels=None):
    print(f"\n  -- fitted k on the age gap, inside bands of {label}")
    print(f"     {'band':>18s} {'fights':>7s} {'k/sd':>8s} {'95% CI':>18s} "
          f"{'P(k>0)':>7s} {'pred_yng':>8s} {'act_yng':>8s}")
    b = pd.cut(D[by].values, edges, include_lowest=True, labels=labels)
    rng = np.random.default_rng(1)
    out = []
    for name, C in D.groupby(b, observed=True):
        if len(C) < 200:
            continue
        sd = C.age_diff.std()
        x = C.age_diff.values / sd
        z = logit(C.p.values)
        k, _ = fit_k(z, x, C.y.values)
        # Bootstrap over FIGHTS: each fight is two mirrored rows and must be
        # resampled as a pair. The three arrays must be indexed by the SAME
        # draw -- drawing separately per array (an easy comprehension bug)
        # destroys the row alignment and returns an interval centred on zero
        # that need not even contain the point estimate.
        o = np.argsort(C.fight_id.values, kind="stable")
        zz, xx, yy, fid = z[o], x[o], C.y.values[o], C.fight_id.values[o]
        st = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
        cnt = np.diff(np.r_[st, len(fid)])
        st = st[cnt == 2]
        pairs = st[:, None] + np.arange(2)[None, :]
        bs = np.empty(400)
        for i in range(400):
            idx = pairs[rng.integers(0, len(st), len(st))].ravel()
            bs[i] = fit_k(zz[idx], xx[idx], yy[idx])[0]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        # mirroring forces the pooled mean to 0.5, so report the YOUNGER
        # fighter's corner, where over/under-confidence is actually visible
        Y = C[C.age_diff < 0]
        print(f"     {str(name):>18s} {len(C)//2:7d} {k:+8.3f} "
              f"[{lo:+.3f},{hi:+.3f}] {np.mean(bs>0):7.3f} "
              f"{Y.p.mean():8.4f} {Y.y.mean():8.4f}")
        out.append((name, k, lo, hi))
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CLEAN, "wf_preds_agetest.csv")
    W = pd.read_csv(src, parse_dates=["date"])
    try:
        O = pd.read_csv(os.path.join(CLEAN, "odds.csv"))
        W = W.merge(O[["fight_id", "p_market_a"]].rename(columns={"p_market_a": "q"}),
                    on="fight_id", how="left")
    except Exception as e:
        print("odds merge skipped:", e)
    D = mirrored(W.dropna(subset=["age_diff", "age_max"]).copy())
    print(f"OOS fights {len(D)//2}, years {D.year.min()}-{D.year.max()}")
    print("k > 0 means the model is TOO HIGH on the younger man in that slice "
          "(age over-weighted there);\nk < 0 means too low (under-weighted).")

    # ------------------------------------------------------------------ F
    print("\n=== F. is the age loading right at every age? ===")
    print(f"    age_max (the older fighter's age): p10={D.age_max.quantile(.1):.1f} "
          f"p50={D.age_max.quantile(.5):.1f} p90={D.age_max.quantile(.9):.1f}")
    band_table(D, "age_max", [0, 30, 33, 36, 100], "age_max (older fighter)",
               labels=["<30", "30-33", "33-36", "36+"])

    # ------------------------------------------------------------------ G
    print("\n=== G. and anywhere else? ===")
    D["abs_elo"] = D.elo_diff.abs()
    band_table(D, "abs_elo", [-1, 25, 60, 120, 1e9], "|Elo gap|",
               labels=["<25", "25-60", "60-120", "120+"])
    band_table(D, "div_ordinal", [-1, 3, 6, 9, 99], "division (light -> heavy)",
               labels=["0-3", "4-6", "7-9", "10+"])

    # ------------------------------------------------------------------ H
    print("\n=== H. the response curve: model vs reality ===")
    print("    log-odds the model spends on the gap, against what the results"
          " support,\n    fitted separately inside each band of the gap itself.")
    D["absgap"] = D.age_diff.abs()
    edges = [0, 2, 4, 6, 9, 100]
    b = pd.cut(D.absgap.values, edges, include_lowest=True)
    print(f"     {'|gap| band':>14s} {'fights':>7s} {'model lo/yr':>12s} "
          f"{'truth lo/yr':>12s} {'market lo/yr':>13s}")
    for name, C in D.groupby(b, observed=True):
        if len(C) < 200:
            continue
        # local slope of each side's log-odds on the signed gap
        m_slope = np.polyfit(C.age_diff.values, logit(C.p.values), 1)[0]
        k, _ = fit_k(np.zeros(len(C)), C.age_diff.values, C.y.values)
        Cq = C.dropna(subset=["q"])
        q_slope = (np.polyfit(Cq.age_diff.values, logit(Cq.q.values), 1)[0]
                   if len(Cq) > 200 else np.nan)
        print(f"     {str(name):>14s} {len(C)//2:7d} {m_slope:12.4f} "
              f"{k:12.4f} {q_slope:13.4f}")
    print("    (truth is a logistic fit of the result on the gap alone inside "
          "the band,\n     so it carries every confound age correlates with -- "
          "read it as a\n     direction check, not a target.)")

    # ------------------------------------------------------------------ I
    print("\n=== I. does an age x age_max interaction pay, out of sample? ===")
    C = D.copy()
    sd = C.age_diff.std()
    C["x1"] = C.age_diff.values / sd
    C["x2"] = C.age_diff.values / sd * (C.age_max.values - C.age_max.mean()) / C.age_max.std()
    z = logit(C.p.values); y = C.y.values
    base = log_loss(y, np.clip(C.p.values, 1e-9, 1 - 1e-9))

    def fit2(zz, X2, yy):
        def nll(k):
            p = np.clip(sig(zz + X2 @ k), 1e-12, 1 - 1e-12)
            return -(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean()
        r = minimize(nll, np.zeros(X2.shape[1]), method="L-BFGS-B")
        return r.x

    for name, cols in (("flat slope only", ["x1"]),
                       ("slope + interaction", ["x1", "x2"]),
                       ("interaction only", ["x2"])):
        X2 = C[cols].values
        oof = np.empty(len(C))
        for yr in sorted(C.year.unique()):
            m = C.year.values == yr
            k = fit2(z[~m], X2[~m], y[~m])
            oof[m] = sig(z[m] + X2[m] @ k)
        kk = fit2(z, X2, y)
        d = log_loss(y, np.clip(oof, 1e-9, 1 - 1e-9)) - base
        print(f"    {name:22s} k = {np.round(kk,4)}   LOYO dlogloss {d:+.5f}")
    print(f"    (baseline log loss {base:.5f}; negative dlogloss = the "
          "correction helps)")

    # what the winning correction implies at particular ages
    k_int = fit2(z, C[["x2"]].values, y)[0]
    mu, sdm = C.age_max.mean(), C.age_max.std()
    print(f"\n    the interaction-only correction, k = {k_int:+.4f}, in plain terms")
    print(f"    (age_max mean {mu:.1f}, sd {sdm:.1f}; k_eff is the extra age "
          f"loading it wants,\n     positive = the model is currently TOO HIGH "
          "on the younger man there)")
    print(f"     {'older man is':>14s} {'k_eff/sd':>9s} {'pts on a 50/50 per '+f'{sd:.1f}':>26s}")
    for a in (26, 29, 32, 35, 38, 41):
        keff = k_int * (a - mu) / sdm
        print(f"     {a:>11d} yr {keff:+9.4f} {(sig(keff)-0.5)*100:>21.2f} pts")





if __name__ == "__main__":
    main()
