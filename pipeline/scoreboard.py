"""
Regenerate everything the API serves as a market scoreboard.

Odds are never model inputs. They enter here, once, at the end, to answer three
questions the model itself cannot:

  1. Is the model better than the market at picking winners?  (No.)
  2. Would betting its opinions have made money?               (No.)
  3. Where exactly does it go wrong?                           (Long-odds dogs.)

This used to be an ad-hoc script run by hand, which meant the weekly refresh
retrained the model and left last month's scoreboard sitting next to it. It is
a module now, and refresh.py calls it.

Everything is computed from walkforward.csv -- fully out-of-sample predictions
from models that were retrained each January and never saw the fights they are
scored on.
"""
from __future__ import annotations
import json, os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import train as T
import betting as B
import final as F

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def market_table(wf: pd.DataFrame, odds: pd.DataFrame) -> list[dict]:
    """Model vs de-vigged market vs always-favourite, on the fights that have
    both a prediction and a price. Scored in both corner orderings."""
    d = wf.merge(odds, on="fight_id", how="inner")
    y2, pm = F.both_corners(d.y, d.p_market_a)
    _, pmod = F.both_corners(d.y, d.p)
    fav = (pm >= 0.5).astype(float)
    rows = [T.report("market", y2, np.clip(pm, 1e-6, 1 - 1e-6)),
            T.report("model", y2, pmod),
            T.report("always_favourite", y2, np.clip(fav, 0.02, 0.98))]
    # accuracy is the number people actually mean by "beats the favourite"
    rows[2]["accuracy"] = float(((fav >= 0.5).astype(int) == y2).mean())
    return rows


def betting_table(b: pd.DataFrame) -> list[dict]:
    """Flat and Kelly staking under a handful of selection rules.

    The price restriction is reported because it is the one durable finding,
    and flagged because the cutoff was chosen after seeing the data.
    """
    ev = b[b.ev > 0]
    band = ev[(ev.odds >= -350) & (ev.odds <= 250)]
    out = [
        B.grade(ev, "every +EV bet"),
        B.grade(ev[ev.odds > 250], "+EV dogs longer than +250"),
        B.grade(band, "+EV, price -350 to +250"),
        B.grade(band, "+EV, price -350 to +250, 1/4 Kelly", stake="kelly"),
        B.grade(b[b.p_market >= 0.5], "always back the favourite"),
    ]
    return [r for r in out if r]


def price_bands(b: pd.DataFrame) -> list[dict]:
    """Where the model's probabilities stop meaning anything."""
    edges = [(-10_000, -300, "-300 or shorter"), (-300, -150, "-300 to -150"),
             (-150, 150, "-150 to +150"), (150, 250, "+150 to +250"),
             (250, 400, "+250 to +400"), (400, 10_000, "+400 or longer")]
    out = []
    for lo, hi, label in edges:
        s = b[(b.odds > lo) & (b.odds <= hi)]
        if len(s) < 50:
            continue
        out.append({"band": label, "bets": int(len(s)),
                    "model_says": round(float(s.p_model.mean()), 4),
                    "market_says": round(float(s.p_market.mean()), 4),
                    "actually_won": round(float(s.won.mean()), 4),
                    "error_pts": round(float((s.p_model.mean() - s.won.mean()) * 100), 1)})
    return out


def by_year(wf: pd.DataFrame) -> list[dict]:
    out = []
    for yr, g in wf.groupby("year"):
        y2, p2 = F.both_corners(g.y, g.p)
        out.append({"year": int(yr), "n": int(len(g)),
                    "log_loss": round(float(T.report("m", y2, p2)["log_loss"]), 4),
                    "accuracy": round(float(T.report("m", y2, p2)["accuracy"]), 4)})
    return out


def main():
    wf = pd.read_csv(f"{CLEAN}/walkforward.csv")
    odds = pd.read_csv(f"{CLEAN}/odds.csv")
    b = B.prepare(wf, odds)

    rep_path = os.path.join(MODELS, "report.json")
    rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    rep["market"] = market_table(wf, odds)
    rep["betting_roi"] = betting_table(b)
    rep["price_bands"] = price_bands(b)
    rep["by_year"] = by_year(wf)
    json.dump(rep, open(rep_path, "w"), indent=1)

    print("=== model vs market (both corner orderings) ===")
    print(pd.DataFrame(rep["market"]).round(4).to_string(index=False))
    print("\n=== betting, walk-forward ===")
    print(pd.DataFrame(rep["betting_roi"]).round(2).to_string(index=False))
    print("\n=== calibration by market price ===")
    print(pd.DataFrame(rep["price_bands"]).to_string(index=False))
    print(f"\nupdated {rep_path}")


if __name__ == "__main__":
    main()
