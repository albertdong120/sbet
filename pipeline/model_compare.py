"""
Three models, three questions, one scale.

  WHO WINS      the winner model, binary
  HOW IT ENDS   the method model, KO / SUB / DEC collapsed across corners
  WHEN IT ENDS  the duration model, over/under the halfway point (binary), and
                its five-way round bucket

Comparing 0.6455 against 0.9838 against 0.6653 is meaningless -- they are log
losses over two, three and five classes with different base rates. The scale
that makes them comparable is the fraction of the AVAILABLE uncertainty each
one removes:

    skill = (H_base - H_model) / H_base

H_base is the entropy of the best no-information forecast for that question:
exactly ln 2 for who-wins (the model is corner-blind, so 50/50 is forced by
symmetry, not estimated), and the empirical class prior for the others. Skill
is 0 for a model that knows nothing and 1 for one that is never wrong, on every
question, whatever the class count.

Then the same number for each question's market, because "is the model good"
and "is the model good FOR THIS QUESTION" are different, and the second one is
what the comparison is really asking. A question where the market itself
extracts little is a question where nobody knows much.

Base rates are computed on the SAME fights the model is scored on, in-sample of
the evaluation set. That flatters every baseline slightly and therefore
understates every skill score slightly -- equally, so the comparison holds.

usage: python3 model_compare.py
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
REPORTS = os.path.join(HERE, "..", "api", "reports")


def ll_multi(y, P, k):
    return float(log_loss(y, P, labels=list(range(k))))


def prior_ll(y, k):
    """Entropy of the empirical class prior -- the best constant forecast."""
    p = np.bincount(y, minlength=k) / len(y)
    P = np.tile(p, (len(y), 1))
    return float(log_loss(y, P, labels=list(range(k))))


def skill(base, model):
    return (base - model) / base


def boot_skill(y, P, base_P, k, n=2000, seed=0, market_P=None):
    """Bootstrap over fights. Baseline is refitted inside each resample so the
    interval covers the whole quantity, not just the numerator."""
    rng = np.random.default_rng(seed)
    N = len(y)
    out = np.empty(n)
    outm = np.empty(n) if market_P is not None else None
    for i in range(n):
        ix = rng.integers(0, N, N)
        yy = y[ix]
        b = prior_ll(yy, k) if base_P is None else ll_multi(yy, base_P[ix], k)
        out[i] = skill(b, ll_multi(yy, P[ix], k))
        if market_P is not None:
            outm[i] = skill(b, ll_multi(yy, market_P[ix], k))
    return out, outm


def two_class(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.column_stack([1 - p, p])


def row(name, question, y, P, k, base_P=None, market_P=None, forced_base=None):
    base = forced_base if forced_base is not None else (
        prior_ll(y, k) if base_P is None else ll_multi(y, base_P, k))
    m = ll_multi(y, P, k)
    s = skill(base, m)
    bs, bm = boot_skill(y, P, base_P, k, market_P=market_P)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    res = dict(model=name, question=question, n=len(y), classes=k,
               base_ll=base, model_ll=m, skill=s, lo=lo, hi=hi)
    if market_P is not None:
        mm = ll_multi(y, market_P, k)
        res.update(market_ll=mm, market_skill=skill(base, mm),
                   share=s / skill(base, mm) if skill(base, mm) else np.nan,
                   share_lo=np.percentile(bs / bm, 2.5),
                   share_hi=np.percentile(bs / bm, 97.5))
    return res


def main():
    rows = []

    # ---------------------------------------------------- WHO WINS
    wf = pd.read_csv(os.path.join(CLEAN, "walkforward.csv"))
    odds = pd.read_csv(os.path.join(CLEAN, "odds.csv"))
    d = wf.merge(odds, on="fight_id", how="inner")
    # both corner orderings, as everything in this repo is scored
    y = np.concatenate([d.y.values, 1 - d.y.values]).astype(int)
    P = two_class(np.concatenate([d.p.values, 1 - d.p.values]))
    Q = two_class(np.concatenate([d.p_market_a.values, 1 - d.p_market_a.values]))
    rows.append(row("winner", "who wins", y, P, 2, market_P=Q,
                    forced_base=float(np.log(2))))

    # ---------------------------------------------------- HOW IT ENDS
    M = pd.read_csv(os.path.join(CLEAN, "wf_audit_method.csv"))
    P3 = np.column_stack([M.a_ko + M.b_ko, M.a_sub + M.b_sub, M.a_dec + M.b_dec])
    P3 = P3 / P3.sum(1, keepdims=True)
    y3 = (M.mlab.values % 3).astype(int)
    mo = pd.read_csv(os.path.join(CLEAN, "method_odds.csv"))
    mm = M.merge(mo, on="fight_id", how="inner")
    rows.append(row("method", "how it ends (KO/SUB/DEC)", y3, P3, 3))
    if len(mm) > 500:
        # de-vig the six prop prices, then collapse to three
        cols = ["mkt_a_ko", "mkt_a_sub", "mkt_a_dec", "mkt_b_ko", "mkt_b_sub", "mkt_b_dec"]
        raw = mm[cols].values
        raw = raw / raw.sum(1, keepdims=True)
        q3 = np.column_stack([raw[:, 0] + raw[:, 3], raw[:, 1] + raw[:, 4],
                              raw[:, 2] + raw[:, 5]])
        P3m = np.column_stack([mm.a_ko + mm.b_ko, mm.a_sub + mm.b_sub,
                               mm.a_dec + mm.b_dec])
        P3m = P3m / P3m.sum(1, keepdims=True)
        y3m = (mm.mlab.values % 3).astype(int)
        # the README documents 2025-26 prop prices as corrupted; exclude them
        keep = mm.year.values <= 2024
        rows.append(row("method", "how it ends, vs the prop market",
                        y3m[keep], P3m[keep], 3, market_P=q3[keep]))

    # ---------------------------------------------------- WHEN IT ENDS
    D = pd.read_csv(os.path.join(REPORTS, "duration_walkforward.csv"))
    D = D.dropna(subset=["p_model", "y_dist"]).copy()
    # the round bucket's label is not carried in the walk-forward file; rebuild
    # it from the fight table the same way duration.py defines the classes
    # (R1, R2, R3, R4-R5, decision).
    fights = pd.read_csv(os.path.join(CLEAN, "fights.csv"))
    f = fights[["fight_id", "end_round", "is_finish"]]
    D = D.merge(f, on="fight_id", how="left")
    er = D.end_round.values
    fin = D.is_finish.values
    D["y_bucket"] = np.where(~fin.astype(bool), 4,
                     np.where(er <= 1, 0, np.where(er == 2, 1,
                     np.where(er == 3, 2, 3))))
    yd = D.y_dist.values.astype(int)
    rows.append(row("duration", "goes the distance (duration model)", yd,
                    two_class(D.p_model.values), 2))
    dm = D.dropna(subset=["p_market"])
    rows.append(row("duration", "goes the distance, vs totals market",
                    dm.y_dist.values.astype(int),
                    two_class(dm.p_model.values), 2,
                    market_P=two_class(dm.p_market.values)))
    # ---- head to head on the one target both models predict ----------
    # y_dist is exactly `went_distance`, and the method model's DEC class is
    # the same event. So the two models can be scored against each other on
    # identical fights and an identical binary label -- the cleanest possible
    # answer to "which is better at this".
    Md = M.copy()
    Md["p_dec"] = (Md.a_dec + Md.b_dec) / (Md.a_ko + Md.b_ko + Md.a_sub +
                                           Md.b_sub + Md.a_dec + Md.b_dec)
    H = D.merge(Md[["fight_id", "p_dec"]], on="fight_id", how="inner")
    if len(H) > 500:
        yh = H.y_dist.values.astype(int)
        rows.append(row("method", "  ...same fights, method model's P(dec)",
                        yh, two_class(H.p_dec.values), 2))
        rows.append(row("duration", "  ...same fights, duration model",
                        yh, two_class(H.p_model.values), 2))
        Hm = H.dropna(subset=["p_market"])
        rows.append(row("blend", "  ...same fights, the two averaged",
                        Hm.y_dist.values.astype(int),
                        two_class((Hm.p_dec.values + Hm.p_model.values) / 2), 2,
                        market_P=two_class(Hm.p_market.values)))

    bcols = [c for c in D.columns if c.startswith("p_bucket_")]
    if bcols and "y_bucket" in D.columns:
        rows.append(row("duration", "which round it ends in (5-way)", D.y_bucket.values.astype(int),
                        D[bcols].values, len(bcols)))

    R = pd.DataFrame(rows)
    print("=== how much of the available uncertainty each model removes ===")
    print("    skill = (baseline log loss - model log loss) / baseline log loss")
    print("    baseline = best no-information forecast for that question\n")
    print(f"{'question':34s} {'n':>6s} {'cls':>4s} {'base ll':>8s} "
          f"{'model ll':>9s} {'skill':>7s} {'95% CI':>16s}")
    for _, r in R.iterrows():
        print(f"{r.question:34s} {r.n:6d} {r.classes:4d} {r.base_ll:8.4f} "
              f"{r.model_ll:9.4f} {r.skill*100:6.2f}% "
              f"[{r.lo*100:5.2f}%,{r.hi*100:5.2f}%]")

    mk = R.dropna(subset=["market_skill"]) if "market_skill" in R else pd.DataFrame()
    if len(mk):
        print("\n=== and against the market that prices the same question ===")
        print(f"{'question':34s} {'model':>7s} {'market':>7s} {'share':>7s} "
              f"{'95% CI':>16s}")
        for _, r in mk.iterrows():
            print(f"{r.question:34s} {r.skill*100:6.2f}% {r.market_skill*100:6.2f}% "
                  f"{r.share*100:6.1f}% "
                  f"[{r.share_lo*100:5.1f}%,{r.share_hi*100:5.1f}%]")
        print("\n    share = how much of the market's own edge over the "
              "baseline the model\n    reproduces. 100% would mean matching "
              "the price.")
    R.to_csv(os.path.join(REPORTS, "model_compare.csv"), index=False)
    print(f"\nwrote {os.path.join(REPORTS, 'model_compare.csv')}")


if __name__ == "__main__":
    main()
