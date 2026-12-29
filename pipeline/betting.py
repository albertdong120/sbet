"""
Betting evaluation. Win rate is NOT the objective -- money is.

Backing every favourite wins ~66% of fights and still loses money, because you
pay -300 for them. Backing underdogs wins ~34% and can still make money, if the
price is long enough. So every strategy here is judged on ROI per unit staked,
with win rate reported alongside purely as context.

The core test is EXPECTED VALUE, not probability difference:

    EV per unit staked = p_model * payout - (1 - p_model)

which is positive exactly when p_model > implied_probability. At long odds a
small probability edge is an enormous EV edge -- a market price of +700
(implied 12.5%) against a model saying +200 (33%) is a +167% EV bet on paper.
Those are precisely the spots this module isolates and grades.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def payout(american) -> np.ndarray:
    """Profit per 1 unit staked, if the bet wins."""
    a = np.asarray(american, dtype=float)
    return np.where(a > 0, a / 100.0, 100.0 / np.abs(a))


def american_from_prob(p: float) -> float:
    """What the model's probability would look like as a moneyline."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -round(100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def fmt_odds(a: float) -> str:
    return f"+{int(a)}" if a > 0 else f"{int(a)}"


def prepare(wf: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """
    One row per SIDE, so every bet is a row. That makes selection rules and
    staking trivial to express and impossible to double count.
    """
    d = wf.merge(odds, on="fight_id", how="inner").copy()
    rows = []
    for side in ("a", "b"):
        o = d[f"odds_{side}"].values
        p_model = d.p.values if side == "a" else (1.0 - d.p.values)
        p_mkt = d.p_market_a.values if side == "a" else (1.0 - d.p_market_a.values)
        won = (d.y.values == 1) if side == "a" else (d.y.values == 0)
        pay = payout(o)
        rows.append(pd.DataFrame({
            "fight_id": d.fight_id.values, "date": d.date.values,
            "year": d.year.values, "side": side,
            "odds": o, "payout": pay,
            "implied_vig": 1.0 / (1.0 + pay),      # what you actually pay
            "p_market": p_mkt,                      # de-vigged market opinion
            "p_model": p_model,
            "won": won.astype(int),
        }))
    b = pd.concat(rows, ignore_index=True)
    b["edge_prob"] = b.p_model - b.implied_vig          # positive => +EV
    b["ev"] = b.p_model * b.payout - (1 - b.p_model)    # per unit staked
    b["is_dog"] = (b.odds > 0).astype(int)
    # "how badly is this mispriced" in odds terms, which is what the eye sees:
    # the market says +700, the model says +200 -> ratio 3.5
    b["model_odds"] = [american_from_prob(p) for p in b.p_model]
    b["odds_ratio"] = (1 + b.payout) / (1 + payout(b.model_odds.values))
    return b


def grade(sel: pd.DataFrame, label: str, stake: str = "flat",
          kelly_frac: float = 0.25, bankroll_report: bool = False) -> dict | None:
    """Return ROI and a bootstrap CI for one selection rule."""
    n = len(sel)
    if n < 30:
        return None
    if stake == "flat":
        size = np.ones(n)
    elif stake == "kelly":
        # f* = (p*b - q) / b, capped and fractional to stay sane
        f = (sel.p_model * sel.payout - (1 - sel.p_model)) / sel.payout
        size = np.clip(f.values * kelly_frac, 0, 0.05)
    else:
        raise ValueError(stake)

    pnl = np.where(sel.won.values == 1, sel.payout.values, -1.0) * size
    staked = size.sum()
    roi = pnl.sum() / staked if staked > 0 else np.nan

    rng = np.random.default_rng(11)
    idx = rng.integers(0, n, size=(3000, n))
    boot = [pnl[i].sum() / max(size[i].sum(), 1e-9) for i in idx]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"strategy": label, "bets": n, "win_rate": float(sel.won.mean()),
            "roi_pct": float(roi * 100), "ci_lo": float(lo * 100),
            "ci_hi": float(hi * 100), "p_lose": float(np.mean(np.array(boot) <= 0)),
            "avg_odds": float(sel.odds.mean()), "total_pnl": float(pnl.sum()),
            "staked": float(staked)}
