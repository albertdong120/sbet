"""
Why the finish-axis correction fails prospectively, and whether anything of it
survives.

The leave-one-year-out screen said the six corrections were worth -0.0048. The
prospective test -- select the features and fit the coefficients on EARLIER
years only, then apply to the next one -- says +0.0024, i.e. worse. Both
numbers are correct; they answer different questions, and the prospective one
is the question a deployment asks.

Three candidate explanations, each with its own variant here:

  CHURN        the forward selection picks a different set every year, so the
               correction is fitted to whichever features happened to look good
               in the past. Variant: freeze the feature list.
  THIN EARLY   2018 is fitted on three years and twelve parameters. Variant:
               require more training years before applying it at all.
  OVERFIT      the coefficients are too free. Variant: sweep the ridge.

Freezing the feature list uses the list chosen on the FULL walk-forward, so it
leaks the future into the early years. It is a diagnostic, not a defence -- if
the correction still fails with that advantage, it fails for real.

usage: python3 method_correct_diag.py
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_correct as MC
import audit_lib as AL

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
LAB = list(range(6))
AUDIT_SIX = ["is_womens", "kd_per15_sum", "layoff_days_diff", "elo_grp_diff",
             "td_def_sum", "ko_pressure_x_rounds"]


def run(W, feats, fixed=None, min_train_years=3, ridge=MC.RIDGE, max_terms=6):
    years = sorted(W.year.unique())
    B, Q, Y, per = [], [], [], []
    for i, yr in enumerate(years):
        if i < min_train_years:
            continue
        past, cur = W[W.year < yr], W[W.year == yr]
        cols = fixed if fixed else MC.select_forward(past, feats, max_terms)
        cols = [c for c in cols if c in W.columns]
        if not cols:
            continue
        raw = MC.build(past, cols)
        st = MC.stats_of(raw)
        th = MC.fit_theta(past[MC.CLASSES].values, MC.standardise(raw, st),
                          past.mlab.values.astype(int), ridge=ridge)
        P6 = cur[MC.CLASSES].values
        q = MC.apply_correction(P6, MC.standardise(MC.build(cur, cols), st), th)
        B.append(P6); Q.append(q); Y.append(cur.mlab.values)
        per.append((int(yr), len(cur),
                    log_loss(cur.mlab.values, q, labels=LAB) -
                    log_loss(cur.mlab.values, P6, labels=LAB)))
    P6 = np.vstack(B); Qq = np.vstack(Q); Yy = np.concatenate(Y)
    d = log_loss(Yy, Qq, labels=LAB) - log_loss(Yy, P6, labels=LAB)
    n = len(Yy)
    rng = np.random.default_rng(0)
    bs = np.empty(600)
    for j in range(600):
        ix = rng.integers(0, n, n)
        bs[j] = (log_loss(Yy[ix], Qq[ix], labels=LAB) -
                 log_loss(Yy[ix], P6[ix], labels=LAB))
    return d, n, per, float(np.mean(bs < 0)), np.percentile(bs, [2.5, 97.5])


def main():
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    feats = meta["features"]
    W = pd.read_csv(os.path.join(CLEAN, "wf_audit_method.csv"), parse_dates=["date"])

    print("pooled 6-class mlogloss change, prospective. negative = the "
          "correction helps.\n")
    print(f"{'variant':46s} {'n':>5s} {'delta':>9s} {'95% CI':>20s} {'P(helps)':>9s}")
    trials = [
        ("selection refit each year (the honest baseline)",
         dict()),
        ("feature list frozen to the audit six (leaks)",
         dict(fixed=AUDIT_SIX)),
        ("frozen six, ridge 10",
         dict(fixed=AUDIT_SIX, ridge=10.0)),
        ("frozen six, ridge 30",
         dict(fixed=AUDIT_SIX, ridge=30.0)),
        ("frozen six, ridge 100",
         dict(fixed=AUDIT_SIX, ridge=100.0)),
        ("frozen, is_womens only",
         dict(fixed=["is_womens"])),
        ("frozen, is_womens + ko_pressure_x_rounds",
         dict(fixed=["is_womens", "ko_pressure_x_rounds"])),
        ("refit each year, at most 2 terms",
         dict(max_terms=2)),
        ("refit each year, 6+ years of history required",
         dict(min_train_years=6)),
        ("frozen six, 6+ years of history required",
         dict(fixed=AUDIT_SIX, min_train_years=6)),
    ]
    results = {}
    for name, kw in trials:
        d, n, per, ph, ci = run(W, feats, **kw)
        results[name] = (d, per)
        print(f"{name:46s} {n:5d} {d:+9.5f} "
              f"[{ci[0]:+.5f},{ci[1]:+.5f}] {ph:9.3f}", flush=True)

    print("\nper-year delta for the frozen-six variant "
          "(negative = helped that year):")
    for yr, n, d in results["feature list frozen to the audit six (leaks)"][1]:
        print(f"   {yr}  n={n:4d}  {d:+.5f}")

    print("\n  Note on the last row of any variant that looks good only on "
          "recent years:\n  choosing the start year after seeing these numbers "
          "is the same mistake the\n  README flags about the -350/+250 price "
          "band. It is reported, not adopted.")


if __name__ == "__main__":
    main()
