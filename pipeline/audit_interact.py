"""
The moderated-level screen: is a feature's loading right EVERYWHERE?

The age audit's actual finding was not that age_diff is over- or under-used on
average -- it is not, and the flat level test says so. It was that the loading
should scale with age_max and does not, so the model is over-weighted in young
matchups and under-weighted in veteran ones, and the two cancel. A screen made
only of level and confidence tests cannot see that, and would have handed back
"age is fine" with a straight face.

So: for every antisymmetric feature x and every moderator m, fit

    logit(p) + k2 * z(x) * s(m)

where s(m) is m's symmetric part (m itself if symmetric, |m| if not), centred
and standardised. k2 != 0 means the model applies a flat loading on x where
the results want one that varies with m.

TWO STAGES, because 46 x 55 = 2,530 tests and bootstrapping all of them is an
hour of arithmetic to answer a question a closed form answers in two minutes:

  1. Likelihood-ratio test for every pair, with the statistic HALVED because
     the mirrored corner copies double the data without doubling the
     information. Benjamini-Hochberg across all 2,530.
  2. Bootstrap over fights for everything that survives, plus the age pair as
     a positive control, to confirm the closed form did not lie.

Read the LOYO number on a survivor as optimistic: it is the best of thousands
of scanned corrections, and the scan is the reason the p-values need BH in the
first place.

usage: python3 audit_interact.py [wf_audit_winner.csv] [--q 0.10] [--boot 600]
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
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    q = float(sys.argv[sys.argv.index("--q") + 1]) if "--q" in sys.argv else 0.10
    nboot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 600
    src = args[0] if args else os.path.join(CLEAN, "wf_audit_winner.csv")

    feats = json.load(open(os.path.join(MODELS, "report.json")))["features"]
    W = pd.read_csv(src, parse_dates=["date"])
    feats = [f for f in feats if f in W.columns]
    D = mirror_preds(W, feats)
    z = AL.logit(D.p.values)
    y = D.y.values
    fid = D.fight_id.values
    n = len(D)
    base_nll = float(log_loss(y, np.clip(D.p.values, 1e-9, 1 - 1e-9)))

    anti = [f for f in feats if AL.is_antisym(f)]
    XL = {f: AL.level_x(f, D[f].values.astype(float))[0] for f in anti}
    SM = {}
    for f in feats:
        s, sd = AL.moderator(f, D[f].values.astype(float))
        if np.nanstd(s) > 0:
            SM[f] = s
    print(f"{n//2} OOS fights, {len(anti)} antisymmetric features x "
          f"{len(SM)} moderators = {len(anti)*len(SM)} tests")
    print(f"baseline log loss {base_nll:.5f}; BH at q={q}\n")

    rows = []
    for i, x in enumerate(anti):
        xv = XL[x]
        if xv is None:
            continue
        for m, sv in SM.items():
            xx = xv * sv
            if not np.isfinite(xx).any() or np.nanstd(xx) == 0:
                continue
            k, nll = AL.fit_k(z, xx, y)
            # LR statistic, halved: the mirrored copy of every fight doubles
            # the rows and none of the information.
            lr = max(n * (base_nll - nll), 0.0)
            rows.append(dict(x=x, m=m, k=k, lr=lr,
                             p=float(stats.chi2.sf(lr, 1))))
        if (i + 1) % 10 == 0:
            print(f"  ...{i+1}/{len(anti)}", flush=True)

    R = pd.DataFrame(rows)
    rej, qv = AL.benjamini_hochberg(R.p.values, q=q)
    R["q_value"], R["flag"] = qv, rej
    R = R.sort_values("p").reset_index(drop=True)

    print(f"\n=== {len(R)} tests, {int(R.flag.sum())} survive BH at q={q} ===")
    surv = R[R.flag].copy()
    ctrl = R[(R.x == "age_diff") & (R.m == "age_max")]
    todo = pd.concat([surv, ctrl]).drop_duplicates(subset=["x", "m"])

    out = []
    for _, r in todo.iterrows():
        xx = XL[r.x] * SM[r.m]
        b = AL.boot_k(z, xx, y, fid, n=nboot, seed=7)
        loyo = AL.loyo_delta(D, xx, base_nll)
        out.append(dict(x=r.x, m=r.m, k=r.k, p_lr=r.p, q=r.q_value,
                        boot_lo=np.percentile(b, 2.5),
                        boot_hi=np.percentile(b, 97.5),
                        p_boot=AL.two_sided_p(b), loyo=loyo,
                        flag=bool(r.flag)))
    B = pd.DataFrame(out).sort_values("p_boot")
    path = os.path.join(CLEAN, "audit_interact_winner.csv")
    R.to_csv(path, index=False)

    print(f"\n{'feature':26s} x {'moderator':22s} {'k2':>8s} {'p_LR':>8s} "
          f"{'q':>7s} {'p_boot':>7s} {'LOYO dll':>9s}")
    for _, r in B.iterrows():
        tag = "***" if r.flag else "(control)"
        print(f"{r.x:26s} x {r.m:22s} {r.k:+8.4f} {r.p_lr:8.5f} {r.q:7.4f} "
              f"{r.p_boot:7.4f} {r.loyo:+9.5f}  {tag}")

    print("\n--- top 15 by nominal p, whether or not they survive ---")
    print(f"{'feature':26s} x {'moderator':22s} {'k2':>8s} {'p_LR':>9s} {'q':>7s}")
    for _, r in R.head(15).iterrows():
        print(f"{r.x:26s} x {r.m:22s} {r.k:+8.4f} {r.p:9.6f} {r.q_value:7.4f}"
              f"{'  ***' if r.flag else ''}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
