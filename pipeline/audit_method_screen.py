"""
The per-feature screen for the 6-class method model, on both of its axes.

A feature can be weighted correctly for one of these and wrongly for the other,
so they are fitted and reported separately.

  FINISH AXIS   how the fight ends: KO vs SUB vs DEC, collapsed across corners.
                This quantity is corner-INVARIANT -- P(the fight ends by KO)
                does not care which man is listed first -- so the correction
                must be symmetric, and the mirrored copy of a row is identical
                to the row. Mirroring here would double the data and halve
                every standard error for free, so this axis is fitted on the
                unmirrored fights.
                correction: add k_ko * s(x) to the KO log-probability and
                k_sub * s(x) to SUB, with DEC as the reference. 2 df.
                s(x) = x for a symmetric column, |x| for an antisymmetric one.

  WINNER AXIS   which corner wins, as this model sees it: P(A) = a_ko + a_sub
                + a_dec. Same two tests as the winner-model screen -- a level
                correction for antisymmetric columns, a confidence correction
                for every column -- fitted on the mirrored set.

Benjamini-Hochberg at q = 0.10 across every test in the run.

usage: python3 audit_method_screen.py [--boot 400] [--q 0.10]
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
import method as M

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
FIN = ["KO", "SUB", "DEC"]


def fit_finish(logp, X2, y3):
    """Add X2 @ k to the KO and SUB log-probabilities, DEC as reference."""
    def nll(k):
        z = logp.copy()
        z[:, 0] = z[:, 0] + X2[:, 0] * k[0]
        z[:, 1] = z[:, 1] + X2[:, 0] * k[1]
        z = z - z.max(1, keepdims=True)
        e = np.exp(z); e /= e.sum(1, keepdims=True)
        return -np.log(np.clip(e[np.arange(len(y3)), y3], 1e-12, None)).mean()
    r = minimize(nll, np.zeros(2), method="L-BFGS-B")
    return r.x, float(r.fun)


def main():
    nboot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 400
    q = float(sys.argv[sys.argv.index("--q") + 1]) if "--q" in sys.argv else 0.10
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    src = ([a for a in sys.argv[1:] if not a.startswith("--")] or
           [os.path.join(CLEAN, "wf_audit_method.csv")])[0]
    W = pd.read_csv(src, parse_dates=["date"])
    feats = [f for f in meta["features"] if f in W.columns]

    # ---------------- finish axis (unmirrored; corner-invariant) ----------
    P3 = np.column_stack([W.a_ko.values + W.b_ko.values,
                          W.a_sub.values + W.b_sub.values,
                          W.a_dec.values + W.b_dec.values])
    P3 = P3 / P3.sum(1, keepdims=True)
    y3 = (W.mlab.values % 3).astype(int)
    logp = np.log(np.clip(P3, 1e-12, 1))
    base3 = float(log_loss(y3, P3, labels=[0, 1, 2]))
    n3 = len(W)
    print(f"method screen: {n3} OOS fights, years {W.year.min()}-{W.year.max()}, "
          f"{len(feats)} features")
    print(f"  finish axis  3-class log loss {base3:.5f}   "
          f"mix KO {np.mean(y3==0):.3f} SUB {np.mean(y3==1):.3f} "
          f"DEC {np.mean(y3==2):.3f}")

    rows = []
    rng = np.random.default_rng(3)
    for i, f in enumerate(feats):
        s, sd = AL.moderator(f, W[f].values.astype(float))
        if np.nanstd(s) == 0:
            continue
        k, nll = fit_finish(logp, s.reshape(-1, 1), y3)
        lr = max(2 * n3 * (base3 - nll), 0.0)
        rows.append(dict(feature=f, axis="finish", test="mix",
                         coef_ko=k[0], coef_sub=k[1], df=2, lr=lr,
                         p=float(stats.chi2.sf(lr, 2))))
        if (i + 1) % 20 == 0:
            print(f"  ...finish {i+1}/{len(feats)}", flush=True)

    # ---------------- winner axis (mirrored) ------------------------------
    pa = W.a_ko.values + W.a_sub.values + W.a_dec.values
    Wm = W.copy()
    Wm["p"] = pa
    Wm["y"] = W.y.values
    m = Wm.copy()
    m["p"] = 1 - m["p"]
    m["y"] = 1 - m["y"]
    for c in feats:
        if AL.is_antisym(c):
            m[c] = -m[c]
    if "div_move_a" in m and "div_move_b" in m:
        m["div_move_a"], m["div_move_b"] = Wm["div_move_b"].values, Wm["div_move_a"].values
    D = pd.concat([Wm, m], ignore_index=True)
    z, y, fid = AL.logit(D.p.values), D.y.values, D.fight_id.values
    basew = float(log_loss(y, np.clip(D.p.values, 1e-9, 1 - 1e-9)))
    print(f"  winner axis  log loss {basew:.5f}  "
          f"acc {((D.p.values>=.5)==y).mean():.4f}  ({len(D)//2} fights, "
          "both corners)")

    nrow = len(D)
    for i, f in enumerate(feats):
        v = D[f].values.astype(float)
        xl, _ = AL.level_x(f, v)
        if xl is not None:
            k, nll = AL.fit_k(z, xl, y)
            lr = max(nrow * (basew - nll), 0.0)
            rows.append(dict(feature=f, axis="winner", test="level", coef_ko=k,
                             coef_sub=np.nan, df=1, lr=lr,
                             p=float(stats.chi2.sf(lr, 1))))
        s, _ = AL.moderator(f, v)
        if np.nanstd(s) > 0:
            xc = z * s
            g, nll = AL.fit_k(z, xc, y)
            lr = max(nrow * (basew - nll), 0.0)
            rows.append(dict(feature=f, axis="winner", test="confidence",
                             coef_ko=g, coef_sub=np.nan, df=1, lr=lr,
                             p=float(stats.chi2.sf(lr, 1))))

    R = pd.DataFrame(rows)
    rej, qv = AL.benjamini_hochberg(R.p.values, q=q)
    R["q_value"], R["flag"] = qv, rej
    R = R.sort_values("p").reset_index(drop=True)
    out = os.path.join(CLEAN, "audit_screen_method.csv")
    R.to_csv(out, index=False)

    print(f"\n=== {len(R)} tests, {int(R.flag.sum())} survive BH at q={q} ===")
    print(f"{'feature':28s} {'axis':7s} {'test':11s} {'coef':>9s} {'coef2':>8s} "
          f"{'p':>9s} {'q':>7s}  flag")
    for _, r in R.head(20).iterrows():
        c2 = "" if not np.isfinite(r.coef_sub) else f"{r.coef_sub:+8.4f}"
        print(f"{r.feature:28s} {r.axis:7s} {r.test:11s} {r.coef_ko:+9.4f} "
              f"{c2:>8s} {r.p:9.6f} {r.q_value:7.4f}  {'***' if r.flag else ''}")

    print("\n=== the p-value distribution against the null ===")
    for ax in ("finish", "winner"):
        p = R[R.axis == ax].p.values
        n = len(p)
        print(f"  {ax:7s} ({n:3d} tests): p<0.05 {int((p<0.05).sum()):3d} "
              f"(expect {n*0.05:4.1f})   p<0.01 {int((p<0.01).sum()):3d} "
              f"(expect {n*0.01:4.1f})   min p {p.min():.5f} "
              f"(expect {1/(n+1):.5f})")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
