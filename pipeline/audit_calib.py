"""
Is the closed-form p-value in the interaction scan trustworthy?

The scan ranks 2,530 tests by a likelihood-ratio p-value, halved to account for
the mirrored corner copies doubling the rows without doubling the information.
If that statistic is conservative, real findings are hiding under it and the
"nothing survives" conclusion is worthless. If it is anti-conservative, the
scan is manufacturing findings.

So: take a stratified sample of pairs across the whole p range, bootstrap each
one properly over fights with enough draws to resolve a small p, and compare.
Also re-run the age pair with 20,000 draws, because at 600 draws its bootstrap
p was pinned at the floor of what 600 draws can express (1/600) and a censored
p-value is not a p-value.

usage: python3 audit_calib.py [--boot 4000]
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as AL
from audit_screen import mirror_preds

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def main():
    nboot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 4000
    feats = json.load(open(os.path.join(MODELS, "report.json")))["features"]
    W = pd.read_csv(os.path.join(CLEAN, "wf_audit_winner.csv"), parse_dates=["date"])
    feats = [f for f in feats if f in W.columns]
    D = mirror_preds(W, feats)
    z, y, fid = AL.logit(D.p.values), D.y.values, D.fight_id.values
    R = pd.read_csv(os.path.join(CLEAN, "audit_interact_winner.csv"))

    XL = {f: AL.level_x(f, D[f].values.astype(float))[0]
          for f in feats if AL.is_antisym(f)}
    SM = {f: AL.moderator(f, D[f].values.astype(float))[0] for f in feats}

    # stratified sample across the p range, plus the age control
    R = R.sort_values("p").reset_index(drop=True)
    idx = sorted(set(list(range(12)) +
                     list(np.linspace(12, len(R) - 1, 22).astype(int))))
    sample = R.loc[idx].copy()
    age = R[(R.x == "age_diff") & (R.m == "age_max")]
    sample = pd.concat([sample, age]).drop_duplicates(subset=["x", "m"])

    print(f"calibrating {len(sample)} pairs with {nboot} bootstrap draws each")
    print(f"{'feature':24s} x {'moderator':22s} {'k2':>8s} {'p_LR':>9s} "
          f"{'p_boot':>9s} {'ratio':>7s}")
    out = []
    for _, r in sample.iterrows():
        xx = XL[r.x] * SM[r.m]
        nb = 20000 if (r.x == "age_diff" and r.m == "age_max") else nboot
        b = AL.boot_k(z, xx, y, fid, n=nb, seed=11)
        pb = AL.two_sided_p(b)
        out.append(dict(x=r.x, m=r.m, k=r.k, p_lr=r.p, p_boot=pb, n_boot=nb))
        print(f"{r.x:24s} x {r.m:22s} {r.k:+8.4f} {r.p:9.5f} {pb:9.5f} "
              f"{(r.p/max(pb,1e-9)):7.2f}", flush=True)

    C = pd.DataFrame(out)
    C.to_csv(os.path.join(CLEAN, "audit_calib_winner.csv"), index=False)
    ok = C[(C.p_boot > 1.5 / C.n_boot) & (C.p_lr > 0)]
    lr = np.log(ok.p_lr.values); lb = np.log(ok.p_boot.values)
    slope, icept = np.polyfit(lb, lr, 1)
    print(f"\n  log p_LR = {slope:.3f} * log p_boot + {icept:.3f}  "
          f"(n={len(ok)}, r={np.corrcoef(lb,lr)[0,1]:.3f})")
    med = np.median(ok.p_lr.values / ok.p_boot.values)
    print(f"  median p_LR / p_boot = {med:.2f}   "
          f"({'LR is conservative' if med > 1.3 else 'LR is anti-conservative' if med < 0.77 else 'the two agree'})")

    # what the scan looks like after recalibrating, if it needs it
    print("\n=== does the scan survive if the LR p-values are rescaled? ===")
    for factor in (1.0, med, 4.0):
        p_adj = np.clip(R.p.values / factor, 1e-12, 1)
        rej, qv = AL.benjamini_hochberg(p_adj, q=0.10)
        print(f"    p_LR / {factor:4.2f}:  {int(rej.sum()):3d} of {len(R)} "
              f"survive BH at q=0.10   (smallest q {qv.min():.4f})")

    print("\n=== the p-value distribution of the whole scan against the null ===")
    p = R.p.values
    n = len(p)
    for thr in (0.05, 0.01, 0.005, 0.001):
        print(f"    p < {thr:<6}: observed {int((p<thr).sum()):4d}   "
              f"expected {n*thr:6.1f}   ratio {(p<thr).sum()/(n*thr):.2f}")
    ecdf_at = lambda t: float((p <= t).mean())
    print(f"    ECDF(0.05) = {ecdf_at(0.05):.4f} vs 0.05 under the null "
          f"-> {'FEWER' if ecdf_at(0.05) < 0.05 else 'MORE'} small p-values "
          "than chance")
    print(f"    smallest p {p.min():.6f}; under the null the smallest of {n} "
          f"lands near {1/(n+1):.6f}")


if __name__ == "__main__":
    main()
