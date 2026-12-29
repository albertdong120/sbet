"""
Sensitivity, done fairly.

The naive sweep compares `age_diff` against `elo_diff` over arbitrary ranges,
which is two mistakes at once:

  1. DIFFERENT UNITS. elo_diff has sd 46.7 and age_diff sd 5.2, so sweeping
     +/-300 Elo against +/-12 years compares 6.4 sd of one against 2.3 sd of
     the other. Sweeps have to be in standard deviations to mean anything.

  2. ONE COLUMN IS NOT ONE CONCEPT. Age lives in two features (age_diff,
     age_max). Skill lives in five (elo_diff, elo_peak_diff, elo_trend_diff,
     elo_str_diff, elo_grp_diff) plus strength of schedule. Sweeping elo_diff
     alone holds the other four at their real values, which are correlated
     with it -- so the model reads the sweep as "his rating moved but his peak,
     trend, striking and grappling ratings did not", and correctly refuses to
     move much. That understates skill and flatters age.

So: sweep by standard deviation, and sweep whole families together.
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "api", "models")

FAMILIES = {
    "age":       ["age_diff"],
    "elo":       ["elo_diff", "elo_peak_diff", "elo_trend_diff",
                  "elo_str_diff", "elo_grp_diff", "avg_opp_elo_diff"],
    "size":      ["listed_lbs_diff", "est_fight_night_lbs_diff", "reach_diff",
                  "height_diff"],
    "record":    ["win_pct_diff", "win_pct_l5_diff", "win_streak_diff",
                  "loss_streak_diff", "n_fights_diff"],
    "striking":  ["slpm_diff", "sapm_diff", "str_acc_diff", "str_def_diff",
                  "kd_per15_diff"],
    "durability": ["ko_loss_rate_diff", "damage_taken_diff", "ko_losses_3y_diff"],
}


def main():
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    X = T.load(2010)
    feats = [f for f in rep["features"] if f in X.columns]
    tr, va, te = T.chrono_split(X)
    S = F.fit_stack(tr, va, feats, rep["params"], seed=7)
    sd = {c: float(X[c].std()) for c in feats}
    base = F.stack_predict(S, te)
    print(f"holdout n={len(te)}  mean p={base.mean():.4f}\n")

    print("=== per-standard-deviation sensitivity, whole families moved together ===")
    print("    each family is shifted by +/- k sd of its own columns; everything")
    print("    else is held at its real value. 'swing' is mean P(A) at +1 sd")
    print("    minus mean P(A) at -1 sd, in percentage points.\n")
    print(f"    {'family':11s} {'cols':>4s}  {'-2sd':>7s} {'-1sd':>7s} {'0':>7s} "
          f"{'+1sd':>7s} {'+2sd':>7s}   {'swing 1sd':>9s} {'swing 2sd':>9s}")
    rows = []
    for fam, cols in FAMILIES.items():
        cols = [c for c in cols if c in feats]
        if not cols:
            continue
        vals = {}
        for k in (-2, -1, 0, 1, 2):
            d = te.copy()
            for c in cols:
                d[c] = te[c].values + k * sd[c] if k else te[c].values
            vals[k] = float(F.stack_predict(S, d).mean())
        sw1 = (vals[1] - vals[-1]) * 100
        sw2 = (vals[2] - vals[-2]) * 100
        rows.append((fam, len(cols), sw1, sw2))
        print(f"    {fam:11s} {len(cols):4d}  " +
              " ".join(f"{vals[k]:7.4f}" for k in (-2, -1, 0, 1, 2)) +
              f"   {sw1:9.2f} {sw2:9.2f}")

    print("\n=== the same, one column at a time (top movers) ===")
    single = []
    for c in feats:
        if sd[c] == 0 or not np.isfinite(sd[c]):
            continue
        lo = float(F.stack_predict(S, te.assign(**{c: te[c].values - sd[c]})).mean())
        hi = float(F.stack_predict(S, te.assign(**{c: te[c].values + sd[c]})).mean())
        single.append((c, (hi - lo) * 100))
    single.sort(key=lambda r: -abs(r[1]))
    print(f"    {'feature':30s} {'swing per +/-1sd (pts)':>22s}")
    for c, s in single[:15]:
        mark = "  <--" if c.startswith("age") else ""
        print(f"    {c:30s} {s:22.2f}{mark}")
    r = [i for i, (c, _) in enumerate(single) if c.startswith("age")]
    print(f"\n    age features rank {', '.join(str(i+1) for i in r)} of {len(single)}")


if __name__ == "__main__":
    main()
