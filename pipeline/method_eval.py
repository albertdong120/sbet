"""
Honest evaluation of the method model against the method (prop) market.

WHY THIS FILE IS SEPARATE FROM THE FIRST PASS
---------------------------------------------
The first prop evaluation reported +86% ROI at the strictest EV threshold.
That is not a result, it is a symptom. Chasing it down:

  * 25 of 3,981 bets carried 84% of the total profit
  * 8 of the 12 years were negative; 2025 (+142%) and 2026 (+112%) carried it
  * the model was calibrated backwards in exactly the bins it was betting
    (says 18.9%, happens 11.4%)
  * and the smoking gun -- the ODDS themselves change character in 2025:

        season      mean margin   share of fights priced UNDER 100%
        2015..2024   20 .. 24%              0.0 .. 0.9%
        2025           0.5%                    34.4%
        2026          -6.2%                    45.1%

A book's six prices must sum to more than 100% -- that gap is how it gets paid.
A third to a half of the 2025-26 fights sum to LESS, which is a market handing
out free money on every one of them. No book does that. Those two seasons are
corrupted (stale/opening lines, or a misjoin), and they are precisely the
seasons producing the profit.

So this module evaluates on CLEAN YEARS ONLY and reports the result whatever
it is. The corrupted seasons are excluded by a hard filter, not by a threshold
that happens to drop them.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

HERE = os.path.dirname(__file__)
CLEAN = os.path.join(HERE, "..", "data", "clean")

CLASSES = ["a_ko", "a_sub", "a_dec", "b_ko", "b_sub", "b_dec"]

# Seasons whose prop prices fail the overround sanity check. A real six-way
# market cannot price below 100%; anything at or under ~5% total margin here is
# a data problem, not a soft book.
BAD_YEARS = (2025, 2026)
MIN_OVERROUND = 0.05


def load() -> pd.DataFrame:
    wf = pd.read_csv(f"{CLEAN}/method_walkforward.csv", parse_dates=["date"])
    mo = pd.read_csv(f"{CLEAN}/method_odds.csv")
    return wf.merge(mo, on="fight_id", how="inner")


def overround_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Median and mean margin, plus the share of fights priced UNDER 100%.

    That last column is the tell. A book's six prices must sum above 100% --
    the gap is how it gets paid. Any fight below 100% is a free lunch that did
    not exist, so a season with a meaningful share of them has bad prices.
    """
    g = df.groupby("year").agg(
        n=("fight_id", "size"),
        median=("method_overround", "median"),
        mean=("method_overround", "mean"),
        max_price=("odds_a_ko", "max"),
        pct_under_100=("method_overround", lambda s: (s < 0).mean()))
    g["median"] = (g["median"] * 100).round(1)
    g["mean"] = (g["mean"] * 100).round(1)
    g["pct_under_100"] = (g.pct_under_100 * 100).round(1)
    return g


def score_models(df: pd.DataFrame) -> dict:
    y = df.mlab.values
    lab = list(range(6))
    base = np.tile(np.bincount(y, minlength=6) / len(y), (len(y), 1))
    return {
        "n": len(df),
        "base_rate": log_loss(y, base, labels=lab),
        "market": log_loss(y, df[[f"mkt_{c}" for c in CLASSES]].values, labels=lab),
        "model": log_loss(y, df[CLASSES].values, labels=lab),
    }


def payout(american: float) -> float:
    """Profit on a 1-unit stake."""
    a = float(american)
    return a / 100.0 if a > 0 else 100.0 / -a


def bets(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (fight, outcome) -- six candidate bets per fight."""
    rows = []
    for i, c in enumerate(CLASSES):
        d = pd.DataFrame({
            "fight_id": df.fight_id.values,
            "year": df.year.values,
            "cls": c,
            "p": df[c].values,
            "mkt": df[f"mkt_{c}"].values,
            "odds": df[f"odds_{c}"].values,
            "won": (df.mlab.values == i).astype(int),
        })
        rows.append(d)
    b = pd.concat(rows, ignore_index=True)
    b = b[np.isfinite(b.odds) & b.odds.ne(0)]
    b["net"] = b.odds.map(payout)
    b["ev"] = b.p * (1.0 + b.net) - 1.0
    return b


def grade(b: pd.DataFrame, label: str, thresholds=(0.0, 0.10, 0.25, 0.50, 1.00)):
    print(f"\n--- {label} (n fights = {b.fight_id.nunique():,}) ---")
    print(f"{'EV >':>6} {'bets':>7} {'hit%':>7} {'pred%':>7} {'ROI':>9} {'boot 5-95%':>18}")
    rng = np.random.default_rng(0)
    for t in thresholds:
        s = b[b.ev > t]
        if len(s) < 25:
            print(f"{t:>6.2f} {len(s):>7}   (too few)")
            continue
        pnl = np.where(s.won.eq(1), s.net, -1.0)
        roi = pnl.mean()
        idx = rng.integers(0, len(pnl), size=(2000, len(pnl)))
        boot = pnl[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [5, 95])
        print(f"{t:>6.2f} {len(s):>7} {s.won.mean()*100:>6.1f}% {s.p.mean()*100:>6.1f}% "
              f"{roi*100:>8.1f}% {lo*100:>8.1f}% .. {hi*100:>6.1f}%")


def calib(b: pd.DataFrame, label: str):
    print(f"\n--- calibration of the bets we would place ({label}) ---")
    s = b[b.ev > 0.25]
    if len(s) < 40:
        print("  too few bets to bin")
        return
    q = pd.qcut(s.p, min(5, s.p.nunique()), duplicates="drop")
    t = s.groupby(q, observed=True).agg(n=("won", "size"), pred=("p", "mean"),
                                        actual=("won", "mean"))
    for k, r in t.iterrows():
        print(f"  p in {str(k):>22}  n={int(r.n):>5}  model {r.pred*100:>5.1f}%  "
              f"actual {r.actual*100:>5.1f}%")


def method_reliability(wf: pd.DataFrame, bins: int = 5) -> list[dict]:
    """Calibration on the question the panel actually answers: how does it end?

    Collapsed across corners, because "KO" is the same event whoever throws it.
    This is the dimension the model is good at -- unlike the joint winner x
    method tails, which is where the betting evaluation lives and dies.
    """
    out = []
    for name, idx in (("KO/TKO", [0, 3]), ("Submission", [1, 4]), ("Decision", [2, 5])):
        p = wf[[CLASSES[k] for k in idx]].sum(axis=1)
        a = wf.mlab.isin(idx).astype(int)
        q = pd.qcut(p, bins, duplicates="drop")
        g = pd.DataFrame({"p": p, "a": a}).groupby(q, observed=True).agg(
            n=("a", "size"), predicted=("p", "mean"), observed=("a", "mean"))
        out.append({"outcome": name,
                    "predicted_overall": round(float(p.mean()), 4),
                    "observed_overall": round(float(a.mean()), 4),
                    "bins": [{"lo": round(float(k.left), 4), "hi": round(float(k.right), 4),
                              "n": int(r.n), "predicted": round(float(r.predicted), 4),
                              "observed": round(float(r.observed), 4)}
                             for k, r in g.iterrows()]})
    return out


def by_distance(wf: pd.DataFrame) -> list[dict]:
    """Does the model's distance effect match the real one?

    This is the check that matters for the UI control: switching a fight from
    three rounds to five has to move the predicted outcome mix by about as much
    as distance actually moves it, or the control is decoration.
    """
    X = pd.read_csv(f"{CLEAN}/features.csv", usecols=["fight_id", "sched_rounds"])
    d = wf.merge(X, on="fight_id", how="left").dropna(subset=["sched_rounds"])
    out = []
    for r, g in d.groupby("sched_rounds"):
        if len(g) < 100:
            continue
        row = {"rounds": int(r), "n": int(len(g))}
        for nm, idx in (("ko", [0, 3]), ("sub", [1, 4]), ("dec", [2, 5])):
            row[f"pred_{nm}"] = round(float(g[[CLASSES[k] for k in idx]].sum(axis=1).mean()), 4)
            row[f"actual_{nm}"] = round(float(g.mlab.isin(idx).mean()), 4)
        out.append(row)
    return out


def write_report(df, clean, wf_all):
    """Persist what the API serves. Everything here is a scoreboard."""
    import json
    reports = os.path.join(HERE, "..", "api", "reports")
    os.makedirs(reports, exist_ok=True)
    s = score_models(clean)
    b = bets(clean)
    roi = []
    for t in (0.0, 0.10, 0.25, 0.50, 1.00):
        sel = b[b.ev > t]
        if len(sel) < 25:
            continue
        pnl = np.where(sel.won.eq(1), sel.net, -1.0)
        roi.append({"ev_threshold": t, "bets": int(len(sel)),
                    "hit_rate": round(float(sel.won.mean()), 4),
                    "model_predicted": round(float(sel.p.mean()), 4),
                    "roi": round(float(pnl.mean()), 4)})
    q = overround_by_year(df).reset_index()
    payload = {
        "scope": "prediction feature only -- not a betting signal",
        "n": s["n"],
        "years": [int(y) for y in sorted(clean.year.unique())],
        "excluded_years": list(BAD_YEARS),
        "log_loss": {"base_rate": round(s["base_rate"], 5),
                     "method_market": round(s["market"], 5),
                     "model": round(s["model"], 5)},
        "reliability": method_reliability(wf_all),
        "by_distance": by_distance(wf_all),
        "prop_roi": roi,
        "data_quality": [{"year": int(r.year), "n": int(r.n),
                          "median_overround": float(r["median"]),
                          "mean_overround": float(r["mean"]),
                          "pct_priced_under_100": float(r.pct_under_100),
                          "usable": int(r.year) not in BAD_YEARS}
                         for _, r in q.iterrows()],
        "verdict": (
            "The model beats the base rate on how a fight ends and is well "
            "calibrated there, but the prop market beats the model on log loss "
            f"({s['market']:.3f} vs {s['model']:.3f}) and flat betting the model's "
            "edges loses money in every clean season. The 2025-26 prop prices are "
            "corrupted (a third to a half of fights priced under 100%, which no "
            "book does) and were excluded; including them fabricates a large "
            "apparent profit. Use these numbers to read a fight, not to bet it."),
    }
    with open(os.path.join(reports, "method_report.json"), "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote api/reports/method_report.json")


def main():
    df = load()
    print("=== method prop odds: overround by season (median, %) ===")
    print(overround_by_year(df).to_string())
    print("\nA six-way market cannot price under 100%. Seasons with a large share of\n"
          "sub-100% fights, or with prices an order of magnitude longer than every\n"
          f"prior season, are excluded as corrupted: {BAD_YEARS}.")

    clean = df[~df.year.isin(BAD_YEARS)].copy()
    print(f"\nkept {len(clean):,} of {len(df):,} fights ({sorted(clean.year.unique())})")

    for name, d in (("ALL YEARS (contaminated)", df), ("CLEAN YEARS ONLY", clean)):
        s = score_models(d)
        print(f"\n=== multiclass log loss -- {name} ===")
        print(f"  n            {s['n']:,}")
        print(f"  base rate    {s['base_rate']:.5f}")
        print(f"  METHOD MKT   {s['market']:.5f}")
        print(f"  our model    {s['model']:.5f}")

    grade(bets(df), "ALL YEARS (contaminated -- do not believe this)")
    grade(bets(clean), "CLEAN YEARS ONLY (2015-2024)")
    calib(bets(clean), "clean years")

    b = bets(clean)
    s = b[b.ev > 0.25]
    if len(s):
        yr = s.groupby("year").apply(
            lambda g: pd.Series({"bets": len(g),
                                 "roi": np.where(g.won.eq(1), g.net, -1.0).mean() * 100}),
            include_groups=False)
        print("\n--- year by year at EV > 0.25 (clean years) ---")
        print(yr.round(1).to_string())

    wf_all = pd.read_csv(f"{CLEAN}/method_walkforward.csv")
    write_report(df, clean, wf_all)


if __name__ == "__main__":
    main()
