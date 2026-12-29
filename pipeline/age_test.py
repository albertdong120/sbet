"""
Is the age gap over-weighted in the winner model?

The claim under test: the model leans too hard on age, so the younger fighter
gets priced too high.

Everything below runs on walk-forward out-of-sample predictions from the
DEPLOYED feature set and hyper-parameters (age_wf.py; retrain each January,
predict the year that follows). Every fight is scored in BOTH corner orderings,
because the model is corner-blind and the archive is not.

  A. residual vs age gap   -- does the model's error slope on the age gap? If
                              age is over-weighted, the model should be too
                              high on the younger man, so the residual (y - p)
                              should rise with age_diff.
  B. logit correction      -- fit k in logit(p) + k * age_diff, leave-one-year-
                              out, bootstrapped over fights. Over-weighting
                              means k > 0 (a correction that partly cancels the
                              model's own age term) and an out-of-sample gain.
  C. empirical anchor      -- among fights that really did have a big age gap,
                              how often did the younger man win, versus what
                              the model and the market said?
  D. the market, same test -- fit the same k on the closing price. If the
                              market wants k ~ 0 and the model wants k > 0, the
                              model is using age harder than the price does.
  E. implied loading       -- partial regression of each side's log-odds on
                              age_diff, controlling for Elo and size. How many
                              log-odds per year of gap does each one spend?

usage: python3 age_test.py [wf_preds.csv]
"""
from __future__ import annotations
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
from scipy.optimize import minimize_scalar
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")

# columns that flip sign when the corners swap
ANTISYM = ["age_diff", "elo_diff", "elo_peak_diff", "elo_trend_diff",
           "listed_lbs_diff", "reach_diff", "height_diff", "n_fights_diff",
           "career_mins_diff", "win_pct_diff", "layoff_days_diff",
           "ko_losses_3y_diff", "damage_taken_diff"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def mirrored(d):
    m = d.copy()
    m["y"] = 1 - m["y"]
    m["p"] = 1 - m["p"]
    if "q" in m:
        m["q"] = 1 - m["q"]
    for c in ANTISYM:
        if c in m:
            m[c] = -m[c]
    return pd.concat([d, m], ignore_index=True)


def fit_k(z, x, y):
    """Best single coefficient on x added to a fixed log-odds offset z."""
    def nll(k):
        p = np.clip(sig(z + k * x), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    r = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded",
                        options={"xatol": 1e-7})
    return float(r.x), float(r.fun)


def boot_k(C, rng, n=800):
    """Bootstrap k over FIGHTS -- each fight is two rows and must resample as a
    pair, or the interval is halved for free."""
    o = np.argsort(C.fight_id.values, kind="stable")
    z, x, y, fid = (logit(C.p.values)[o], C.xw.values[o], C.y.values[o],
                    C.fight_id.values[o])
    starts = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
    counts = np.diff(np.r_[starts, len(fid)])
    assert set(counts.tolist()) == {2}, f"rows per fight: {set(counts.tolist())}"
    pairs = starts[:, None] + np.arange(2)[None, :]
    nf = len(starts)
    out = np.empty(n)
    for i in range(n):
        idx = pairs[rng.integers(0, nf, nf)].ravel()
        out[i] = fit_k(z[idx], x[idx], y[idx])[0]
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CLEAN, "wf_preds_agetest.csv")
    W = pd.read_csv(src, parse_dates=["date"])
    try:
        O = pd.read_csv(os.path.join(CLEAN, "odds.csv"))
        col = [c for c in O.columns if c.lower() in
               ("p_market_a", "p_a", "prob_a", "q", "market_p_a")][0]
        W = W.merge(O[["fight_id", col]].rename(columns={col: "q"}),
                    on="fight_id", how="left")
    except Exception as e:
        print("odds merge skipped:", e)

    D = mirrored(W.dropna(subset=["age_diff"]).copy())
    D["res"] = D.y - D.p
    nf = len(D) // 2
    print(f"OOS fights {nf}  years {D.year.min()}-{D.year.max()}  "
          f"(scored both corners, rows {len(D)})")
    print(f"baseline logloss {log_loss(D.y, np.clip(D.p,1e-6,1-1e-6)):.5f}  "
          f"acc {((D.p>=.5).astype(int)==D.y).mean():.4f}")
    print(f"age_diff sd {D.age_diff.std():.2f} years, "
          f"|gap| p50 {D.age_diff.abs().median():.1f}  p90 {D.age_diff.abs().quantile(.9):.1f}")

    # ------------------------------------------------------------------ A
    print("\n=== A. does the model's error slope on the age gap? ===")
    print("    age_diff = age(A) - age(B); negative means A is the YOUNGER man.")
    edges = [-30, -8, -5, -3, -1.5, -0.001, 0.001, 1.5, 3, 5, 8, 30]
    b = pd.cut(D.age_diff.values, edges, include_lowest=True)
    g = D.groupby(b).agg(n=("y", "size"), pred=("p", "mean"), act=("y", "mean"))
    g["fights"] = g.n / 2
    g["gap_pts"] = (g.act - g.pred) * 100
    g["se_pts"] = np.sqrt(g.act * (1 - g.act) / g.fights) * 100
    print(g[["fights", "pred", "act", "gap_pts", "se_pts"]].round(4).to_string())
    r = np.corrcoef(D.age_diff.values, D.res.values)[0, 1]
    print(f"corr(age gap, residual) = {r:+.4f}"
          "   (positive => model too high on the younger man)")

    # the same, restricted to fights the age gap actually matters in
    big = D[D.age_diff.abs() >= 5]
    print(f"\n  |age gap| >= 5 years only ({len(big)//2} fights): "
          f"pred {big.p.mean():.4f}  actual {big.y.mean():.4f}  "
          f"gap {(big.y.mean()-big.p.mean())*100:+.2f} pts")

    # ------------------------------------------------------------------ B
    print("\n=== B. does adding k*(age gap) to the log-odds help? ===")
    rng = np.random.default_rng(0)
    C = D.dropna(subset=["age_diff"]).copy()
    sd = C.age_diff.std()
    C["xw"] = C.age_diff.values / sd
    C["z"] = logit(C.p.values)

    oof = np.zeros(len(C)); ks = []
    for yr in sorted(C.year.unique()):
        m = C.year.values == yr
        k, _ = fit_k(C.z.values[~m], C.xw.values[~m], C.y.values[~m])
        oof[m] = sig(C.z.values[m] + k * C.xw.values[m])
        ks.append((yr, k))
    base = log_loss(C.y, np.clip(C.p, 1e-9, 1 - 1e-9))
    new_ = log_loss(C.y, np.clip(oof, 1e-9, 1 - 1e-9))
    print(f"   leave-one-year-out: ll {base:.5f} -> {new_:.5f} ({new_-base:+.5f})")
    print("   fitted k by year: " + ", ".join(f"{y}:{k:+.3f}" for y, k in ks))

    k_all, ll_all = fit_k(C.z.values, C.xw.values, C.y.values)
    boot = boot_k(C, rng)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"   pooled k = {k_all:+.4f} per sd ({sd:.2f} yr)  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]  P(k>0) = {np.mean(boot > 0):.3f}")
    print(f"   in-sample ll {base:.5f} -> {ll_all:.5f} ({ll_all-base:+.5f})")
    print(f"   that k moves a 50/50 fight by {(sig(k_all)-0.5)*100:+.2f} pts "
          f"per {sd:.1f} years of gap")

    # a correction that only acts past a threshold -- if the model is fine in
    # the bulk and wrong in the tail, this is where it shows
    print("\n   -- correction acting only beyond a threshold (leave-one-year-out)")
    for thr in (0, 3, 5, 8):
        x = np.sign(C.age_diff.values) * np.maximum(C.age_diff.abs().values - thr, 0) / 5.0
        n_aff = int((x != 0).sum() // 2)
        z = C.z.values; y = C.y.values
        oo = C.p.values.copy()
        kk = []
        for yr in sorted(C.year.unique()):
            m = C.year.values == yr
            k, _ = fit_k(z[~m], x[~m], y[~m])
            oo[m] = sig(z[m] + k * x[m]); kk.append(k)
        d_ll = log_loss(y, np.clip(oo, 1e-9, 1 - 1e-9)) - base
        k_p, _ = fit_k(z, x, y)
        print(f"     beyond {thr} yr: {n_aff:5d} fights affected  "
              f"pooled k {k_p:+.4f} per 5yr  LOYO dll {d_ll:+.5f}")

    # ------------------------------------------------------------------ C
    print("\n=== C. the empirical anchor: how do big age gaps actually go? ===")
    Y = D[D.age_diff < 0].copy()          # A is the younger fighter
    Y["younger_by"] = -Y.age_diff
    Y["bucket"] = pd.cut(Y.younger_by, [0, 2, 4, 6, 8, 100], right=False)
    g = Y.groupby("bucket").agg(n=("y", "size"), pred=("p", "mean"),
                                act=("y", "mean"), elo=("elo_diff", "mean"))
    g["fights"] = g.n
    g["gap_pts"] = (g.act - g.pred) * 100
    g["se_pts"] = np.sqrt(g.act * (1 - g.act) / g.fights) * 100
    if "q" in Y.columns:
        g["mkt"] = Y.dropna(subset=["q"]).groupby("bucket").q.mean()
    print("   (younger fighter in corner A; 'act' = how often he won)")
    print(g.drop(columns=["n"]).round(4).to_string())

    print("\n   ... and where the age gap points the OTHER way to Elo")
    S = Y[Y.elo_diff < 0]                  # younger AND lower-rated
    S = S.assign(bucket=pd.cut(-S.age_diff, [0, 2, 4, 6, 8, 100], right=False))
    g2 = S.groupby("bucket").agg(fights=("y", "size"), pred=("p", "mean"),
                                 act=("y", "mean"), elo=("elo_diff", "mean"))
    g2["gap_pts"] = (g2.act - g2.pred) * 100
    g2["se_pts"] = np.sqrt(g2.act * (1 - g2.act) / g2.fights) * 100
    print(g2.round(4).to_string())

    # ------------------------------------------------------------------ D
    if "q" in D.columns and D.q.notna().sum() > 400:
        M = D.dropna(subset=["q"]).copy()
        sdm = M.age_diff.std()
        xm = M.age_diff.values / sdm
        k_mkt, ll_mkt = fit_k(logit(M.q.values), xm, M.y.values)
        k_mod, ll_mod = fit_k(logit(M.p.values), xm, M.y.values)
        print(f"\n=== D. the same test on the closing price (n={len(M)//2} fights) ===")
        print(f"   MARKET wants k = {k_mkt:+.4f} per sd   "
              f"ll {log_loss(M.y,np.clip(M.q,1e-9,1-1e-9)):.5f} -> {ll_mkt:.5f}")
        print(f"   MODEL  wants k = {k_mod:+.4f} per sd   "
              f"ll {log_loss(M.y,np.clip(M.p,1e-9,1-1e-9)):.5f} -> {ll_mod:.5f}")
        print("   (both on the same fights. k>0 means that side is too high on"
              " the younger man.)")

        # ---------------------------------------------------------------- E
        print("\n=== E. implied age loading: log-odds spent per year of gap ===")
        ctrl = [c for c in ("elo_diff", "listed_lbs_diff", "reach_diff",
                            "height_diff", "n_fights_diff") if c in M.columns]
        A_ = M.dropna(subset=["age_diff"] + ctrl)
        Xd = np.column_stack([A_.age_diff.values] +
                             [A_[c].values for c in ctrl])
        Xd = np.column_stack([Xd, np.ones(len(Xd))])
        for name, z in (("model", logit(A_.p.values)),
                        ("market", logit(A_.q.values))):
            beta, *_ = np.linalg.lstsq(Xd, z, rcond=None)
            print(f"   {name:6s}: {beta[0]:+.4f} log-odds per year of age gap "
                  f"(controlling for {', '.join(ctrl)})")
        # what the OUTCOME implies, same controls, on the logit scale
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(max_iter=2000, C=1e6, fit_intercept=False)
        lr.fit(Xd, A_.y.values)
        print(f"   {'truth':6s}: {lr.coef_[0][0]:+.4f} log-odds per year "
              f"(logistic fit to the actual results, same controls)")
    else:
        print("\n=== D/E skipped: no usable market probability ===")


if __name__ == "__main__":
    main()
