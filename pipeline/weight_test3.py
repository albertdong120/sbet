"""
Part 3: the saturation question.

Part 2 showed the model's response to the weight gap flattens out past about
20 lb -- a 50 lb gap moves the prediction no further than a 20 lb one. This
asks whether that flattening costs anything: fit a correction that only acts
on gaps beyond a threshold, leave-one-year-out, and see if it pays.
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, warnings
from sklearn.metrics import log_loss
from scipy.optimize import minimize_scalar
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")

def sig(z): return 1.0 / (1.0 + np.exp(-z))
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def fit_k(z, x, y):
    def nll(k):
        p = np.clip(sig(z + k * x), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded", options={"xatol": 1e-7})
    return float(r.x), float(r.fun)

W = pd.read_csv(os.path.join(CLEAN, "wf_preds_weighttest.csv"), parse_dates=["date"])
O = pd.read_csv(os.path.join(CLEAN, "odds.csv"))
W = W.merge(O[["fight_id", "p_market_a"]].rename(columns={"p_market_a": "q"}),
            on="fight_id", how="left")
m = W.copy(); m["y"] = 1 - m.y; m["p"] = 1 - m.p; m["q"] = 1 - m.q
for c in ("listed_lbs_diff", "est_fight_night_lbs_diff", "elo_diff"):
    m[c] = -m[c]
D = pd.concat([W, m], ignore_index=True).dropna(subset=["listed_lbs_diff"])
rng = np.random.default_rng(0)

print(f"OOS fights {len(D)//2}, years {D.year.min()}-{D.year.max()}")

print("\n=== I. a correction that only acts past a threshold ===")
print("    x = signed pounds of gap BEYOND the threshold, 0 inside it.")
for thr in (0, 10, 20, 30):
    x = np.sign(D.listed_lbs_diff.values) * np.maximum(
        D.listed_lbs_diff.abs().values - thr, 0) / 10.0     # per 10 lb beyond thr
    z = logit(D.p.values); y = D.y.values
    n_aff = int((x != 0).sum() // 2)
    # leave-one-year-out
    oof = sig(z.copy())
    for yr in sorted(D.year.unique()):
        sel = D.year.values == yr
        k, _ = fit_k(z[~sel], x[~sel], y[~sel])
        oof[sel] = sig(z[sel] + k * x[sel])
    base = log_loss(y, np.clip(sig(z), 1e-9, 1 - 1e-9))
    new = log_loss(y, np.clip(oof, 1e-9, 1 - 1e-9))
    k_all, ll_all = fit_k(z, x, y)
    # bootstrap over fights
    o = np.argsort(D.fight_id.values, kind="stable")
    zs, xs_, ys = z[o], x[o], y[o]
    fid = D.fight_id.values[o]
    starts = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
    pairs = starts[:, None] + np.arange(2)[None, :]
    nf = len(starts)
    boot = np.empty(500)
    for i in range(500):
        idx = pairs[rng.integers(0, nf, nf)].ravel()
        boot[i] = fit_k(zs[idx], xs_[idx], ys[idx])[0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  beyond {thr:>2} lb  (affects {n_aff:>4} fights)  "
          f"k={k_all:+.4f}/10lb  CI [{lo:+.4f},{hi:+.4f}]  P(k>0)={np.mean(boot>0):.3f}  "
          f"LOYO ll {base:.5f}->{new:.5f} ({new-base:+.5f})")

print("\n=== J. same question asked of the market ===")
M = D.dropna(subset=["q"])
for thr in (0, 10, 20, 30):
    x = np.sign(M.listed_lbs_diff.values) * np.maximum(
        M.listed_lbs_diff.abs().values - thr, 0) / 10.0
    k, ll = fit_k(logit(M.q.values), x, M.y.values)
    base = log_loss(M.y, np.clip(M.q, 1e-9, 1 - 1e-9))
    km, llm = fit_k(logit(M.p.values), x, M.y.values)
    basem = log_loss(M.y, np.clip(M.p, 1e-9, 1 - 1e-9))
    print(f"  beyond {thr:>2} lb   market k={k:+.4f} (ll {base:.5f}->{ll:.5f})   "
          f"model k={km:+.4f} (ll {basem:.5f}->{llm:.5f})   n={len(M)//2}")

print("\n=== K. would the correction have made money? ===")
print("    flat 1u on every model +EV pick, model price vs closing price")
M = D.dropna(subset=["q"]).copy()
vig_free = M.q.values
for thr, label in ((None, "no correction"), (0, "corrected, all gaps"),
                   (20, "corrected, gaps beyond 20 lb")):
    if thr is None:
        p = M.p.values
    else:
        x = np.sign(M.listed_lbs_diff.values) * np.maximum(
            M.listed_lbs_diff.abs().values - thr, 0) / 10.0
        k, _ = fit_k(logit(M.p.values), x, M.y.values)
        p = sig(logit(M.p.values) + k * x)
    dec = 1.0 / np.clip(vig_free, 1e-6, 1 - 1e-6)          # fair-odds payout, no vig
    edge = p * dec - 1.0
    bet = edge > 0.02
    if bet.sum() == 0:
        print(f"  {label}: no bets"); continue
    pnl = np.where(M.y.values[bet] == 1, dec[bet] - 1, -1.0)
    print(f"  {label:<30} bets {bet.sum()//2:>4}  ROI {pnl.mean()*100:+.2f}% "
          f"(vs a zero-vig book, so this is the ceiling)")
