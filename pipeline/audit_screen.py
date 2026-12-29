"""
The per-feature screen for the winner model.

For every deployed feature, two questions, both answered on the same
walk-forward out-of-sample predictions:

  LEVEL       is the model's loading on this feature wrong?
              correction: logit(p) + k * z(x).  Antisymmetric columns only --
              see audit_lib for why a symmetric column cannot carry one.
              k > 0 means the model under-uses the feature in its own
              direction; k < 0 means it over-uses it.

  CONFIDENCE  is the model over- or under-confident in the region this feature
              marks out?
              correction: logit(p) * (1 + g * s(x)), s symmetric and centred.
              g > 0 means real edges are BIGGER than stated where s is high
              (the model is under-confident there); g < 0 means it is
              over-confident there.

Both are bootstrapped over fights and corrected for multiple testing with
Benjamini-Hochberg at q = 0.10 across every test in the run. Without that
correction, 110 tests at p < 0.05 hand you five findings from noise, and they
will be the five you find most interesting.

usage: python3 audit_screen.py [wf_audit_winner.csv] [--boot N] [--q 0.10]
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as AL

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def mirror_preds(W, feats):
    """Corner-swapped copy: negate the antisymmetric columns, flip y and p."""
    m = W.copy()
    m["y"] = 1 - m["y"]
    m["p"] = 1 - m["p"]
    if "q" in m:
        m["q"] = 1 - m["q"]
    for c in feats:
        if AL.is_antisym(c):
            m[c] = -m[c]
    if "div_move_a" in m and "div_move_b" in m:
        m["div_move_a"], m["div_move_b"] = W["div_move_b"].values, W["div_move_a"].values
    return pd.concat([W, m], ignore_index=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    nboot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 400
    q = float(sys.argv[sys.argv.index("--q") + 1]) if "--q" in sys.argv else 0.10
    src = args[0] if args else os.path.join(CLEAN, "wf_audit_winner.csv")

    feats = [f for f in json.load(open(os.path.join(MODELS, "report.json")))["features"]]
    W = pd.read_csv(src, parse_dates=["date"])
    feats = [f for f in feats if f in W.columns]
    try:
        O = pd.read_csv(os.path.join(CLEAN, "odds.csv"))
        W = W.merge(O[["fight_id", "p_market_a"]].rename(columns={"p_market_a": "q"}),
                    on="fight_id", how="left")
    except Exception as e:
        print("odds merge skipped:", e)

    D = mirror_preds(W, feats)
    z = AL.logit(D.p.values)
    y = D.y.values
    fid = D.fight_id.values
    base = float(log_loss(y, np.clip(D.p.values, 1e-9, 1 - 1e-9)))
    n_anti = sum(AL.is_antisym(f) for f in feats)
    print(f"{len(D)//2} OOS fights, years {D.year.min()}-{D.year.max()}, "
          f"{len(feats)} features ({n_anti} antisymmetric, {len(feats)-n_anti} symmetric)")
    print(f"baseline log loss {base:.5f}  acc {((D.p.values>=.5)==y).mean():.4f}")
    print(f"bootstrap {nboot} resamples over fights; BH at q={q}\n")

    rows = []
    for i, f in enumerate(feats):
        v = D[f].values.astype(float)
        if not np.isfinite(v).any():
            continue
        # ---- level test (antisymmetric columns only) ----
        xl, sdl = AL.level_x(f, v)
        if xl is not None:
            k, _ = AL.fit_k(z, xl, y)
            b = AL.boot_k(z, xl, y, fid, n=nboot, seed=i)
            rows.append(dict(feature=f, test="level", coef=k, sd=sdl,
                             lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                             p=AL.two_sided_p(b),
                             loyo=AL.loyo_delta(D, xl, base)))
        # ---- confidence test (every column) ----
        s, sds = AL.moderator(f, v)
        if np.nanstd(s) > 0:
            xc = z * s
            g, _ = AL.fit_k(z, xc, y)
            b = AL.boot_k(z, xc, y, fid, n=nboot, seed=1000 + i)
            rows.append(dict(feature=f, test="confidence", coef=g, sd=sds,
                             lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                             p=AL.two_sided_p(b),
                             loyo=AL.loyo_delta(D, xc, base)))
        if (i + 1) % 10 == 0:
            print(f"  ...{i+1}/{len(feats)} features", flush=True)

    R = pd.DataFrame(rows)
    rej, qv = AL.benjamini_hochberg(R.p.values, q=q)
    R["q_value"], R["flag"] = qv, rej
    R = R.sort_values("p").reset_index(drop=True)
    out = os.path.join(CLEAN, "audit_screen_winner.csv")
    R.to_csv(out, index=False)

    print(f"\n=== {len(R)} tests, {int(R.flag.sum())} survive BH at q={q} ===")
    print("    coef: level k = log-odds per sd of the feature (>0 = model "
          "under-uses it)")
    print("          confidence g = fractional change in the calibration slope "
          "per sd (>0 = under-confident there)")
    print("    loyo: leave-one-year-out change in log loss from applying the "
          "correction (negative = it helps)\n")
    show = R.head(20)
    print(f"{'feature':30s} {'test':11s} {'coef':>8s} {'95% CI':>18s} "
          f"{'p':>7s} {'q':>7s} {'LOYO dll':>9s}  flag")
    for _, r in show.iterrows():
        print(f"{r.feature:30s} {r.test:11s} {r.coef:+8.4f} "
              f"[{r.lo:+.3f},{r.hi:+.3f}] {r.p:7.4f} {r.q_value:7.4f} "
              f"{r.loyo:+9.5f}  {'***' if r.flag else ''}")
    print(f"\nwrote {out}")

    print("\n--- positive control: age_diff should look WELL weighted on the "
          "level test\n    and its defect should show on age_max confidence "
          "(that is what the\n    age audit found; if the screen disagrees, the "
          "screen is wrong) ---")
    for _, r in R[R.feature.isin(["age_diff", "age_max"])].iterrows():
        print(f"    {r.feature:12s} {r.test:11s} coef {r.coef:+.4f} "
              f"p {r.p:.4f} q {r.q_value:.4f} LOYO {r.loyo:+.5f}")


if __name__ == "__main__":
    main()
