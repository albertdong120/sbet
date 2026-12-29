"""
Is weight under-weighted in the winner model?

The claim under test: the model leans too hard on Elo and not hard enough on
size, so a high-Elo fighter who is much lighter gets priced too high.

Method. Walk-forward out-of-sample predictions (retrain each January), then
three independent checks:
  A. residual-vs-weight    -- does the model's error slope on the weight gap?
  B. logit correction      -- does adding k * (weight gap) to the log-odds help,
                              with k fitted on one half of the OOS years and
                              scored on the other?
  C. the stated scenario   -- fights where the higher-Elo fighter is the LIGHTER
                              one, bucketed by how much lighter.
Plus the same checks against the closing market price where odds exist.
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api", "reports")
CLEAN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "clean")
KEEP = ["listed_lbs_diff", "est_fight_night_lbs_diff", "elo_diff", "division",
        "is_catchweight", "frame_index_sum", "reach_diff", "height_diff", "div_ordinal"]


def walk_forward_keep(X, feats, params, start_year=2018, seed=7):
    out = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = F.fit_stack(tr, va, feats, params, seed=seed)
        p = F.stack_predict(S, te)
        d = pd.DataFrame({"fight_id": te.fight_id.values, "date": te.date.values,
                          "year": yr, "y": te.y.values, "p": p})
        for c in KEEP:
            if c in te.columns:
                d[c] = te[c].values
        out.append(d)
        print(f"  {yr}: n={len(te)} ll={log_loss(te.y, np.clip(p,1e-6,1-1e-6)):.4f}", flush=True)
    return pd.concat(out, ignore_index=True)


def mirrored(d):
    """Score every fight in both corner orderings -- the model is corner-blind,
    the archive's corner labelling is not."""
    m = d.copy()
    m["y"] = 1 - m["y"]; m["p"] = 1 - m["p"]
    for c in ("listed_lbs_diff", "est_fight_night_lbs_diff", "elo_diff",
              "reach_diff", "height_diff"):
        if c in m: m[c] = -m[c]
    if "q" in m: m["q"] = 1 - m["q"]
    return pd.concat([d, m], ignore_index=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def sig(z): return 1.0 / (1.0 + np.exp(-z))


def fit_k(z, x, y):
    """Best single coefficient on x added to a fixed log-odds offset z.
    Newton on the offset logistic -- exact, and fast enough to bootstrap."""
    from scipy.optimize import minimize_scalar
    def nll(k):
        p = sig(z + k * x)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    r = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded",
                        options={"xatol": 1e-6})
    return float(r.x), float(r.fun)


def main():
    X = T.load(2010)
    feats = json.load(open(os.path.join(OUT, "..", "models", "report.json")))["features"]
    params = json.load(open(os.path.join(OUT, "..", "models", "report.json")))["params"]
    feats = [f for f in feats if f in X.columns]
    print(f"loaded {len(X)} fights, {len(feats)} features")

    cache = os.path.join(CLEAN, "wf_preds_weighttest.csv")
    if os.path.exists(cache) and "--refit" not in sys.argv:
        W = pd.read_csv(cache, parse_dates=["date"])
        print("using cached walk-forward preds", len(W))
    else:
        print("walk-forward:")
        W = walk_forward_keep(X, feats, params)
        W.to_csv(cache, index=False)

    # attach market price where we have it
    try:
        O = pd.read_csv(os.path.join(CLEAN, "odds.csv"))
        if "fight_id" in O.columns:
            cols = [c for c in O.columns if c.lower() in ("p_market_a", "p_a", "prob_a", "q", "market_p_a")]
            if cols:
                W = W.merge(O[["fight_id", cols[0]]].rename(columns={cols[0]: "q"}),
                            on="fight_id", how="left")
    except Exception as e:
        print("odds merge skipped:", e)

    D = mirrored(W.dropna(subset=["listed_lbs_diff"]).copy())
    D["res"] = D.y - D.p
    n_f = len(D) // 2
    print(f"\nOOS fights {n_f}  (scored in both corners, rows {len(D)})")
    print(f"baseline logloss {log_loss(D.y, np.clip(D.p,1e-6,1-1e-6)):.5f} "
          f"acc {((D.p>=.5).astype(int)==D.y).mean():.4f}")

    # ---------- A. residual vs weight gap -------------------------------
    print("\n=== A. does the model's error slope on the weight gap? ===")
    for col in ("listed_lbs_diff", "est_fight_night_lbs_diff"):
        x = D[col].values
        edges = ([-200, -30, -20, -12, -6, -0.001, 0.001, 6, 12, 20, 30, 200]
                 if col == "listed_lbs_diff" else
                 [-30, -8, -5, -3, -1.5, -0.001, 0.001, 1.5, 3, 5, 8, 30])
        b = pd.cut(x, edges, include_lowest=True)
        g = D.groupby(b).agg(n=("y", "size"), pred=("p", "mean"), act=("y", "mean"))
        g["gap_pts"] = (g.act - g.pred) * 100
        g["se_pts"] = np.sqrt(g.act * (1 - g.act) / (g.n / 2)) * 100
        print(f"\n-- {col} (rows are corner-mirrored; n/2 = fights)")
        print(g.round(4).to_string())
        ok = ~np.isnan(x)
        r = np.corrcoef(x[ok], D.res.values[ok])[0, 1]
        print(f"corr(weight gap, residual) = {r:+.4f}")

    # ---------- B. logit correction, fitted out of sample ---------------
    # k is fitted leave-one-year-out, so every prediction it is scored on comes
    # from a year whose fights never touched the fit. A bootstrap over FIGHTS
    # (not mirrored rows) gives the interval.
    print("\n=== B. does adding k*(weight gap) to the log-odds help? ===")
    rng = np.random.default_rng(0)
    for col in ("listed_lbs_diff", "est_fight_night_lbs_diff"):
        C = D.dropna(subset=[col]).copy()
        s_ = C[col].std()
        C["xw"] = C[col].values / s_
        C["z"] = logit(C.p.values)
        print(f"\n-- {col}  (sd = {s_:.2f} lb, n = {len(C)//2} fights)")

        # leave-one-year-out
        oof = np.zeros(len(C)); ks = []
        for yr in sorted(C.year.unique()):
            m = C.year.values == yr
            k, _ = fit_k(C.z.values[~m], C.xw.values[~m], C.y.values[~m])
            oof[m] = sig(C.z.values[m] + k * C.xw.values[m]); ks.append((yr, k))
        base = log_loss(C.y, np.clip(C.p, 1e-9, 1 - 1e-9))
        new_ = log_loss(C.y, np.clip(oof, 1e-9, 1 - 1e-9))
        print(f"   leave-one-year-out: ll {base:.5f} -> {new_:.5f} ({new_-base:+.5f})")
        print(f"   fitted k by year: " + ", ".join(f"{y}:{k:+.3f}" for y, k in ks))

        # Pooled k, with a bootstrap over FIGHTS. Each fight contributes
        # exactly two rows (the two corner orderings), so the pair has to be
        # resampled together -- treating the mirrored copy as an independent
        # observation would halve the interval for free.
        k_all, ll_all = fit_k(C.z.values, C.xw.values, C.y.values)
        o = np.argsort(C.fight_id.values, kind="stable")
        zc, xc, yc, fid = (C.z.values[o], C.xw.values[o], C.y.values[o],
                           C.fight_id.values[o])
        starts = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
        counts = np.diff(np.r_[starts, len(fid)])
        assert set(counts.tolist()) == {2}, f"rows per fight: {set(counts.tolist())}"
        nf = len(starts)
        pairs = starts[:, None] + np.arange(2)[None, :]
        boot = np.empty(600)
        for i in range(600):
            idx = pairs[rng.integers(0, nf, nf)].ravel()   # one resample, all three
            boot[i] = fit_k(zc[idx], xc[idx], yc[idx])[0]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"   pooled k = {k_all:+.4f} per sd  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"P(k>0) = {np.mean(boot > 0):.3f}")
        print(f"   in-sample ll {base:.5f} -> {ll_all:.5f} ({ll_all-base:+.5f})")
        print(f"   that k moves a 50/50 fight by {(sig(k_all)-0.5)*100:+.2f} pts "
              f"per {s_:.1f} lb of gap")

    # ---------- C. the stated scenario ----------------------------------
    print("\n=== C. higher Elo but lighter: is the model too high on him? ===")
    S = D[(D.elo_diff > 0) & (D.listed_lbs_diff < 0)].copy()   # A = higher Elo, lighter
    S["lighter_by"] = -S.listed_lbs_diff
    bins = [0, 5, 10, 20, 30, 1000]
    S["bucket"] = pd.cut(S.lighter_by, bins, right=False)
    g = S.groupby("bucket").agg(n=("y", "size"), pred=("p", "mean"), act=("y", "mean"),
                                elo=("elo_diff", "mean"))
    g["fights"] = g.n / 2
    g["gap_pts"] = (g.act - g.pred) * 100
    g["se_pts"] = np.sqrt(g.act * (1 - g.act) / g.fights) * 100
    print(g.round(4).to_string())

    print("\n   ... and the same fights with a big Elo edge (elo_diff > 100):")
    S2 = S[S.elo_diff > 100]
    g2 = S2.groupby("bucket").agg(n=("y", "size"), pred=("p", "mean"), act=("y", "mean"))
    g2["fights"] = g2.n / 2
    g2["gap_pts"] = (g2.act - g2.pred) * 100
    g2["se_pts"] = np.sqrt(g2.act * (1 - g2.act) / g2.fights) * 100
    print(g2.round(4).to_string())

    # ---------- D. the market, same questions ---------------------------
    if "q" in D.columns and D.q.notna().sum() > 400:
        M = D.dropna(subset=["q"]).copy()
        print(f"\n=== D. same test on the market price (n={len(M)//2} fights) ===")
        for col in ("listed_lbs_diff", "est_fight_night_lbs_diff"):
            Mc = M.dropna(subset=[col])
            sd = Mc[col].std()
            k, ll = fit_k(logit(Mc.q.values), Mc[col].values / sd, Mc.y.values)
            print(f"   {col}: market best k = {k:+.4f} per sd ({sd:.2f} lb), "
                  f"ll {log_loss(Mc.y,np.clip(Mc.q,1e-9,1-1e-9)):.5f} -> {ll:.5f}  "
                  f"n={len(Mc)//2}")
        # and the model on the same fights, for a like-for-like comparison
        for col in ("listed_lbs_diff", "est_fight_night_lbs_diff"):
            Mc = M.dropna(subset=[col])
            sd = Mc[col].std()
            k, ll = fit_k(logit(Mc.p.values), Mc[col].values / sd, Mc.y.values)
            print(f"   {col}: MODEL  best k = {k:+.4f} per sd, on the same fights")
    else:
        print("\n=== D. skipped: no usable market probability column ===")


if __name__ == "__main__":
    main()
