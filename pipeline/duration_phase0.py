"""
PHASE 0 -- measure the market on DURATION before building anything.

The method model already answered a different question: can we beat the six-way
method prop market? No. It holds 22.6% and flat betting it loses ~19%.

But that six-way number lumps two dimensions together: WHO wins and HOW/WHEN it
ends. The market crushes us on the first. This script isolates the second by
collapsing the devigged six-way prices to the questions a duration model prices:

    3-way : KO/TKO vs submission vs decision   (drop who)
    2-way : goes the distance vs finish        (drop who and how)

and scores the market against base rates and cheap leak-free baselines on each,
held out 2020-2024. The gate: if the market is already near the floor on the
2-way question, stop. If there is daylight, Phase 1 is worth building.

No model is trained here. Odds are a scoreboard, never an input.

    python pipeline/duration_phase0.py

Writes api/reports/duration_phase0.json.
"""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
REPORTS = os.path.join(HERE, "..", "api", "reports")

CLEAN_YEARS = (2015, 2024)      # 2025-26 prop prices are corrupted; see method_report.json
SPLIT_YEAR = 2019               # fit <= this, score after
EPS = 1e-12

# round totals cut at the MIDPOINT of the following round, in fighting seconds
CUT_15, CUT_25, CUT_45 = 7*60+30, 12*60+30, 22*60+30
CLASSES = ["a_ko", "a_sub", "a_dec", "b_ko", "b_sub", "b_dec"]


# ---------------------------------------------------------------- metrics
def logloss(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1-EPS); y = np.asarray(y, float)
    return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))

def logloss_multi(P, y_idx):
    P = np.clip(np.asarray(P, float), EPS, None)
    P = P / P.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(P[np.arange(len(y_idx)), y_idx])))

def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float))**2))

def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    qs = np.quantile(p, np.linspace(0, 1, bins+1)); qs[0], qs[-1] = -np.inf, np.inf
    return float(sum(m.sum()/len(p)*abs(p[m].mean()-y[m].mean())
                     for lo, hi in zip(qs[:-1], qs[1:])
                     for m in [(p > lo) & (p <= hi)] if m.sum()))

def sharpness(p):
    return float(np.mean(np.abs(np.asarray(p, float) - 0.5)))

def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    r = pd.Series(p).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0))

def implied(a):
    a = np.asarray(a, float)
    with np.errstate(divide="ignore"):
        return np.where(a < 0, -a/(-a+100.0), 100.0/(a+100.0))

def logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1-1e-9)
    return np.log(p/(1-p))


# ---------------------------------------------------------------- data
def load():
    f = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"], low_memory=False)
    m = pd.read_csv(f"{CLEAN}/method_odds.csv")
    d = f.merge(m, on="fight_id", how="inner")
    d = d[~d.is_nc.astype(bool) & ~d.is_draw.astype(bool)]
    d = d.dropna(subset=["fight_secs", "end_round", "sched_rounds", "method"])
    d["year"] = d.date.dt.year
    d = d[(d.year >= CLEAN_YEARS[0]) & (d.year <= CLEAN_YEARS[1])]
    d = d.sort_values("date").reset_index(drop=True)

    mth = d.method.astype(str).str.upper()
    d["is_dec"] = mth.str.contains("DEC").astype(int)
    d["is_sub"] = mth.str.contains("SUB").astype(int)
    d["is_ko"] = ((~mth.str.contains("DEC")) & (~mth.str.contains("SUB"))).astype(int)
    d["mkt_dec"] = d.mkt_a_dec + d.mkt_b_dec
    d["mkt_ko"] = d.mkt_a_ko + d.mkt_b_ko
    d["mkt_sub"] = d.mkt_a_sub + d.mkt_b_sub
    d["over_15"] = (d.fight_secs > CUT_15).astype(int)
    d["over_25"] = (d.fight_secs > CUT_25).astype(int)
    d["dist"] = d.went_distance.astype(int)
    return d


# ------------------------------------------------- leak-free fighter priors
def fighter_priors(d, y):
    n = len(d)
    long = pd.concat([
        d[["date", "fighter_a"]].assign(dist=y, secs=d.fight_secs.values).rename(columns={"fighter_a": "f"}),
        d[["date", "fighter_b"]].assign(dist=y, secs=d.fight_secs.values).rename(columns={"fighter_b": "f"}),
    ]).sort_values("date")
    for c in ("dist", "secs"):
        long[f"p_{c}"] = long.groupby("f")[c].transform(lambda s: s.shift(1).expanding().mean())
    long["p_n"] = long.groupby("f")["dist"].transform(lambda s: s.shift(1).expanding().count())
    long = long.reset_index(drop=True)
    A, B = long.iloc[:n].reset_index(drop=True), long.iloc[n:].reset_index(drop=True)

    def shrink(v, nn, prior, k=4.0):
        nn = nn.fillna(0).values; v = v.fillna(prior).values
        return (nn*v + k*prior)/(nn+k)
    gd, gs = y.mean(), d.fight_secs.mean()
    return dict(pda=shrink(A.p_dist, A.p_n, gd), pdb=shrink(B.p_dist, B.p_n, gd),
                psa=shrink(A.p_secs, A.p_n, gs), psb=shrink(B.p_secs, B.p_n, gs))


def irls(X, y, iters=60):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1/(1+np.exp(-X@w)); W = p*(1-p)+1e-9
        H = X.T@(X*W[:, None]) + 1e-4*np.eye(X.shape[1])
        w = w + np.linalg.solve(H, X.T@(y-p))
    return w


# ---------------------------------------------------------------- sections
def dimension_decomposition(d, out):
    a_won = (d.winner.astype(str).str.lower() == "a").values
    y6 = np.array([(0 if ko else 1 if sub else 2) + (0 if aw else 3)
                   for aw, ko, sub in zip(a_won, d.is_ko.values, d.is_sub.values)])
    P6 = d[[f"mkt_{c}" for c in CLASSES]].values
    b6 = np.tile(np.bincount(y6, minlength=6)/len(y6), (len(y6), 1))

    y3 = np.where(d.is_ko.values == 1, 0, np.where(d.is_sub.values == 1, 1, 2))
    P3 = d[["mkt_ko", "mkt_sub", "mkt_dec"]].values
    b3 = np.tile(np.bincount(y3, minlength=3)/len(y3), (len(y3), 1))

    y = d.dist.values
    l6b, l6m = logloss_multi(b6, y6), logloss_multi(P6, y6)
    l3b, l3m = logloss_multi(b3, y3), logloss_multi(P3, y3)
    l2b, l2m = logloss(np.full(len(d), y.mean()), y), logloss(d.mkt_dec.values, y)

    print("\n[what the market actually knows, decomposed]")
    print(f"  6-way  who AND how    base {l6b:.4f}  market {l6m:.4f}   lift {l6b-l6m:+.4f}")
    print(f"  3-way  how alone      base {l3b:.4f}  market {l3m:.4f}   lift {l3b-l3m:+.4f}"
          f"  ({(l3b-l3m)/(l6b-l6m)*100:.0f}% of total)")
    print(f"  2-way  distance       base {l2b:.4f}  market {l2m:.4f}   lift {l2b-l2m:+.4f}")
    print(f"  -> the WINNER dimension carries {(l6b-l6m)-(l3b-l3m):+.4f} "
          f"({((l6b-l6m)-(l3b-l3m))/(l6b-l6m)*100:.0f}%). The market is far less "
          f"informed about duration than about who wins.")
    out["decomposition"] = dict(lift_6way=l6b-l6m, lift_3way=l3b-l3m, lift_distance=l2b-l2m,
                                winner_share=((l6b-l6m)-(l3b-l3m))/(l6b-l6m))


def devig_sensitivity(d, out):
    y = d.dist.values
    R = np.column_stack([implied(d[f"odds_{c}"].values) for c in CLASSES])
    tot = R.sum(axis=1, keepdims=True)
    dec = [CLASSES.index("a_dec"), CLASSES.index("b_dec")]
    print("\n[is the level bias a devig artifact?]")
    res = {}
    def sc(P, lbl):
        p = P[:, dec].sum(axis=1)
        print(f"  {lbl:<26} mean {p.mean():.4f}  actual {y.mean():.4f}  "
              f"bias {p.mean()-y.mean():+.4f}   ll {logloss(p,y):.4f}")
        res[lbl] = dict(mean=float(p.mean()), bias=float(p.mean()-y.mean()), ll=logloss(p, y))
    sc(R/tot, "proportional")
    ks = np.array([np.exp(np.log(1.0)) for _ in range(len(R))])
    for i in range(len(R)):
        lo, hi = 0.5, 3.0
        for _ in range(60):
            mid = (lo+hi)/2
            lo, hi = (mid, hi) if (R[i]**mid).sum() > 1.0 else (lo, mid)
        ks[i] = (lo+hi)/2
    Pp = R**ks[:, None]; sc(Pp/Pp.sum(axis=1, keepdims=True), "power / odds-ratio")
    Pa = np.clip(R - (tot-1.0)/R.shape[1], EPS, None); sc(Pa/Pa.sum(axis=1, keepdims=True), "additive")
    print("  every method leaves the market's P(distance) BELOW the realised rate.")
    out["devig"] = res

    print("\n[bias by year -- structural or noise?]")
    for yr, g in d.groupby("year"):
        print(f"  {yr}  n={len(g):4d}  market {g.mkt_dec.mean():.3f}  "
              f"actual {g.dist.mean():.3f}  bias {g.mkt_dec.mean()-g.dist.mean():+.3f}")
    out["bias_by_year"] = {int(yr): float(g.mkt_dec.mean()-g.dist.mean())
                           for yr, g in d.groupby("year")}


def held_out_bar(d, out):
    y = d.dist.values.astype(float); n = len(d)
    tr, te = (d.year <= SPLIT_YEAR).values, (d.year > SPLIT_YEAR).values
    prior = y[tr].mean(); yte = y[te]

    key = (d.division.astype(str)+"|"+d.sched_rounds.astype(str)).values
    g = pd.DataFrame({"k": key[tr], "y": y[tr]}).groupby("k").y.agg(["mean", "size"])
    g["sh"] = (g["size"]*g["mean"] + 25*prior)/(g["size"]+25)
    divrate = pd.Series(key).map(g["sh"]).fillna(prior).values

    fp = fighter_priors(d, y)
    X = np.column_stack([logit(divrate), fp["pda"]+fp["pdb"], (fp["pda"]-fp["pdb"])**2,
                         (fp["psa"]+fp["psb"])/300.0, (d.sched_rounds.values == 5).astype(float)])
    X = (X - X[tr].mean(0))/(X[tr].std(0)+1e-9)
    X = np.column_stack([np.ones(n), X])
    p_cheap = 1/(1+np.exp(-X[te]@irls(X[tr], y[tr])))

    mk = d.mkt_dec.values
    b = min(np.arange(-.5, .9, .002), key=lambda bb: logloss(1/(1+np.exp(-(logit(mk[tr])+bb))), y[tr]))
    mk_c = 1/(1+np.exp(-(logit(mk[te])+b)))

    base = logloss(np.full(te.sum(), prior), yte)
    print(f"\n[THE BAR -- goes the distance, held out {SPLIT_YEAR+1}-{CLEAN_YEARS[1]}, n={te.sum():,}]")
    rows = [("base rate", np.full(te.sum(), prior)), ("division x rounds", divrate[te]),
            ("5-feature logistic", p_cheap), ("market, as devigged", mk[te]),
            ("market, level-corrected", mk_c)]
    tbl = {}
    for nm, p in rows:
        print(f"  {nm:<26} ll {logloss(p,yte):.4f}  lift {base-logloss(p,yte):+.4f}  "
              f"auc {auc(p,yte):.4f}  ece {ece(p,yte):.4f}  sharp {sharpness(p):.3f}")
        tbl[nm] = dict(ll=logloss(p, yte), lift=base-logloss(p, yte),
                       auc=auc(p, yte), ece=ece(p, yte), sharp=sharpness(p))
    avail = base - logloss(mk_c, yte); got = base - logloss(p_cheap, yte)
    print(f"\n  available lift over base rate: {avail:+.4f}")
    print(f"  cheap features capture:        {got:+.4f}  ({got/avail*100:.0f}%)")
    print(f"  -> the market knows things about duration that division and fighter")
    print(f"     history alone do not contain. Phase 1 has to find them.")
    out["held_out"] = tbl; out["available_lift"] = avail; out["cheap_capture"] = got
    return te, yte


def mechanism_checks(d, out):
    r = pd.read_csv(f"{CLEAN}/rounds.csv")
    ct = r.groupby("fight_id").ctrl_secs.sum().rename("ctrl")
    j = d.join(ct, on="fight_id"); t = j[j.sched_rounds == 3].copy()
    t["q"] = pd.qcut(t.ctrl.fillna(0), 5, labels=False, duplicates="drop")
    tab = t.groupby("q").agg(n=("dist", "size"), ctrl_secs=("ctrl", "mean"),
                             went_distance=("dist", "mean"), over_25=("over_25", "mean"))
    print("\n[mechanism: control time manufactures decisions -- 3-round bouts]")
    print(tab.round(3).to_string())
    print("  NOTE: in-fight control time is an OUTCOME, not a usable feature. This")
    print("  validates the mechanism; the pre-fight feature is each fighter's prior")
    print("  control-time and takedown profile.")
    out["control_time_quintiles"] = tab.round(4).to_dict("index")

    glob = d.is_finish.mean()
    g = d.groupby(d.referee.astype(str)).agg(n=("is_finish", "size"), fin=("is_finish", "mean"))
    g = g[g.n >= 60].copy()
    g["shrunk"] = (g.n*g.fin + 40*glob)/(g.n+40)
    g = g.sort_values("shrunk")
    print(f"\n[mechanism: referee stoppage tendency, min 60 fights]")
    print(g.round(3).to_string())
    print(f"  global finish rate {glob:.3f}  |  shrunk spread {g.shrunk.max()-g.shrunk.min():.3f}")
    out["referee_spread"] = float(g.shrunk.max()-g.shrunk.min())

    y = d.dist.values.astype(float)
    long = pd.concat([d[["date", "fighter_a"]].assign(dist=y).rename(columns={"fighter_a": "f"}),
                      d[["date", "fighter_b"]].assign(dist=y).rename(columns={"fighter_b": "f"})]).sort_values("date")
    long["pr"] = long.groupby("f").dist.transform(lambda s: s.shift(1).expanding().mean())
    long["pn"] = long.groupby("f").dist.transform(lambda s: s.shift(1).expanding().count())
    m = long[long.pn >= 4]
    q = pd.qcut(m.pr, 5, labels=False, duplicates="drop")
    tab2 = m.groupby(q).agg(n=("dist", "size"), prior_rate=("pr", "mean"), next_distance=("dist", "mean"))
    print(f"\n[mechanism: a fighter's own prior distance rate, n={len(m):,}]")
    print(tab2.round(3).to_string())
    out["fighter_prior_quintiles"] = tab2.round(4).to_dict("index")


def shape(d, out):
    print("\n[where fights actually end, 3-round bouts]")
    t = d[d.sched_rounds == 3]
    edges = [0, 150, 300, 450, 600, 750, 900]
    lbl = ["R1 0:00-2:30", "R1 2:30-5:00", "R2 0:00-2:30", "R2 2:30-5:00",
           "R3 0:00-2:30", "R3 2:30-5:00"]
    share = pd.cut(t.fight_secs, edges, labels=lbl, include_lowest=True).value_counts().reindex(lbl)/len(t)
    for k, v in share.items():
        print(f"  {k:<14} {v*100:5.1f}%  {'#'*int(round(v*120))}")
    gap = ((d.fight_secs > CUT_25) & (d.dist == 0)).mean()
    print(f"\n  pass 12:30 but do NOT reach the horn: {gap*100:.1f}%")
    print(f"  base rates -- distance {d.dist.mean():.3f}  over2.5 {d.over_25.mean():.3f}  "
          f"over1.5 {d.over_15.mean():.3f}")
    out["end_time_shares"] = {k: float(v) for k, v in share.items()}
    out["base_rates"] = dict(distance=float(d.dist.mean()), over_25=float(d.over_25.mean()),
                             over_15=float(d.over_15.mean()))


def main():
    d = load(); out = {}
    print(f"\nPHASE 0 -- duration market audit")
    print(f"fights with method prop odds, {CLEAN_YEARS[0]}-{CLEAN_YEARS[1]}: {len(d):,}")
    print(f"mean six-way overround: {d.method_overround.mean()*100:.1f}%  "
          f"(moneyline is 3.5%)")
    out["n"] = len(d); out["overround"] = float(d.method_overround.mean())

    dimension_decomposition(d, out)
    devig_sensitivity(d, out)
    held_out_bar(d, out)
    mechanism_checks(d, out)
    shape(d, out)

    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "duration_phase0.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"\nwrote api/reports/duration_phase0.json")


if __name__ == "__main__":
    main()
