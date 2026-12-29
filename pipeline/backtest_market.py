"""
The past-fights test, scored against the prices that were actually available.

Rebuilds walkforward.csv on the repo's own protocol -- deployed feature set and
hyper-parameters from report.json, retrain every January, start 2015 -- then
scores the model against the de-vigged closing market and the always-back-the-
favourite baseline on exactly the fights where a real price exists.

Two things this does that a bare accuracy number does not:

  BOTH CORNERS   the archive's first-listed fighter wins 56.8% of the time and
                 the model is corner-blind, so a one-way score reports the
                 dataset's corner bias as model error. Everything is scored in
                 both orderings, as final.both_corners does.

  AN INTERVAL    accuracy on ~5k fights has a standard error near 0.7 points,
                 which is the same size as most of the differences people argue
                 about. The model-minus-market gap is bootstrapped over fights,
                 paired -- both are scored on the SAME fight in every resample,
                 which is the whole point, since the question is not "how good
                 is the model" but "is it better or worse than the price".

usage:
  python3 backtest_market.py            # reuse walkforward.csv if present
  python3 backtest_market.py --refit    # regenerate it (~5 min)
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F, betting as B

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
WF = os.path.join(CLEAN, "walkforward.csv")


def build_wf(seed=7, start_year=2015):
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    X = T.load(2010)
    feats = [f for f in rep["features"] if f in X.columns]
    print(f"walk-forward: {len(X)} fights, {len(feats)} deployed features, "
          f"retrain every January from {start_year}")
    wf = F.walk_forward(X, feats, rep["params"], start_year=start_year)
    wf.to_csv(WF, index=False)
    return wf


def acc(y, p):
    return float(((np.asarray(p) >= 0.5).astype(int) == np.asarray(y)).mean())


def main():
    if "--refit" in sys.argv or not os.path.exists(WF):
        wf = build_wf()
    else:
        wf = pd.read_csv(WF)
        print(f"using cached {WF} ({len(wf)} fights)")
    odds = pd.read_csv(os.path.join(CLEAN, "odds.csv"))

    d = wf.merge(odds, on="fight_id", how="inner")
    print(f"\n{len(wf)} walk-forward fights, {len(d)} of them with a real "
          f"closing price ({100*len(d)/len(wf):.1f}%)")
    print(f"years {int(d.year.min())}-{int(d.year.max())}")

    y2, pm = F.both_corners(d.y, d.p_market_a)
    _, pmod = F.both_corners(d.y, d.p)
    fav = (pm >= 0.5).astype(float)

    rows = [T.report("market (de-vigged)", y2, np.clip(pm, 1e-6, 1 - 1e-6)),
            T.report("sbet model", y2, pmod),
            T.report("always the favourite", y2, np.clip(fav, 0.02, 0.98))]
    rows[2]["accuracy"] = acc(y2, fav)
    R = pd.DataFrame(rows)[["model", "n", "accuracy", "log_loss", "brier",
                            "auc", "ece"]]
    print("\n=== accuracy on fights that had a real price, both corners ===")
    print(R.round(4).to_string(index=False))

    # ---- paired bootstrap over fights ----------------------------------
    n = len(d)
    rng = np.random.default_rng(0)
    ya, pa, qa = d.y.values, d.p.values, d.p_market_a.values
    diffs = np.empty(3000)
    dm = np.empty(3000)
    for i in range(3000):
        ix = rng.integers(0, n, n)
        yy = np.concatenate([ya[ix], 1 - ya[ix]])
        pp = np.concatenate([pa[ix], 1 - pa[ix]])
        qq = np.concatenate([qa[ix], 1 - qa[ix]])
        diffs[i] = acc(yy, pp) - acc(yy, qq)
        dm[i] = acc(yy, pp)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    mlo, mhi = np.percentile(dm, [2.5, 97.5])
    a_mod = acc(y2, pmod); a_mkt = acc(y2, pm)
    print(f"\n=== the number, hedged ===")
    print(f"  model accuracy        {a_mod*100:.2f}%   "
          f"95% CI [{mlo*100:.2f}%, {mhi*100:.2f}%]")
    print(f"  market accuracy       {a_mkt*100:.2f}%")
    print(f"  model - market        {(a_mod-a_mkt)*100:+.2f} pts   "
          f"95% CI [{lo*100:+.2f}, {hi*100:+.2f}]   "
          f"P(model better) = {np.mean(diffs > 0):.3f}")
    print("  (paired: both are scored on the same fights in every resample)")

    # ---- where the accuracy comes from ---------------------------------
    print("\n=== accuracy by market price band ===")
    b = B.prepare(wf, odds)
    a_side = b[b.side == "a"].copy()
    a_side["band"] = pd.cut(a_side.odds, [-10000, -300, -150, 150, 250, 400, 10000],
                            labels=["-300 or shorter", "-300 to -150",
                                    "-150 to +150", "+150 to +250",
                                    "+250 to +400", "+400 or longer"])
    g = a_side.groupby("band", observed=True).apply(
        lambda x: pd.Series({
            "fights": len(x),
            "model_acc": acc(x.won.values, x.p_model.values),
            "market_acc": acc(x.won.values, x.p_market.values),
            "model_says": x.p_model.mean(),
            "market_says": x.p_market.mean(),
            "actually_won": x.won.mean()}))
    g["model_err_pts"] = (g.model_says - g.actually_won) * 100
    print(g.round(4).to_string())

    # ---- and what it is worth at the window ----------------------------
    print("\n=== betting the model's opinions at those prices ===")
    ev = b[b.ev > 0]
    band = ev[(ev.odds >= -350) & (ev.odds <= 250)]
    for name, sel in (("every +EV bet", ev),
                      ("+EV dogs longer than +250", ev[ev.odds > 250]),
                      ("+EV, price -350 to +250", band),
                      ("always back the favourite",
                       b[b.p_market >= 0.5])):
        if not len(sel):
            continue
        stake = np.ones(len(sel))
        profit = np.where(sel.won.values == 1, sel.payout.values, -1.0)
        roi = profit.sum() / stake.sum()
        bs = np.array([np.mean(profit[rng.integers(0, len(profit), len(profit))])
                       for _ in range(2000)])
        print(f"  {name:28s} n={len(sel):5d}  win {sel.won.mean()*100:5.1f}%  "
              f"ROI {roi*100:+6.2f}%  95% CI "
              f"[{np.percentile(bs,2.5)*100:+.2f}, {np.percentile(bs,97.5)*100:+.2f}]")
    print("\n  Bets are one row per side, flat 1 unit. ROI is per unit staked.")


if __name__ == "__main__":
    main()
