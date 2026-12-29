"""
Part 2 of the weight audit.

E. Counterfactual sensitivity -- hold a real fight fixed and sweep the weight
   gap. How many points of win probability does the model actually move? Same
   sweep for Elo, so the two are on one scale.
F. The empirical anchor -- among fights that really did have a big weight gap,
   how often did the bigger fighter win, versus what the model and the market
   said?
G. The direct intervention -- retrain with the weight features given more
   influence (XGBoost feature_weights biases column sampling toward them) and
   see whether out-of-sample log loss improves or degrades.
H. Joint fit -- is Elo over-used at the same time weight is under-used?
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
WEIGHT_FEATS = {"listed_lbs_diff", "est_fight_night_lbs_diff", "frame_index_sum",
                "div_move_a", "div_move_b", "div_exp_diff", "div_ordinal"}


def sig(z): return 1.0 / (1.0 + np.exp(-z))
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def load():
    rep = json.load(open(os.path.join(MODELS, "report.json")))
    X = T.load(2010)
    feats = [f for f in rep["features"] if f in X.columns]
    return X, feats, rep["params"]


# ---------------------------------------------------------------- E
def sensitivity(S, te, feats):
    print("\n=== E. how far does the model actually move on weight vs Elo? ===")
    for col, grid, unit in (
            ("listed_lbs_diff", np.arange(-50, 51, 10), "lb (listed)"),
            ("est_fight_night_lbs_diff", np.arange(-12, 13, 3), "lb (est. cage weight)"),
            ("elo_diff", np.arange(-300, 301, 60), "Elo")):
        if col not in feats:
            print(f"  {col}: not in the model"); continue
        base = te.copy()
        rows = []
        for v in grid:
            d = base.copy(); d[col] = float(v)
            rows.append((v, float(F.stack_predict(S, d).mean())))
        lo, hi = rows[0][1], rows[-1][1]
        print(f"\n  -- {col}: sweeping {grid[0]} to {grid[-1]} {unit}")
        print("     " + "  ".join(f"{v:+.0f}:{p*100:.1f}%" for v, p in rows))
        span = (hi - lo) * 100
        per = span / (grid[-1] - grid[0])
        print(f"     total swing {span:+.1f} pts  =  {per*10:+.2f} pts per 10 units")


# ---------------------------------------------------------------- F
def empirical(D):
    print("\n=== F. fights that really did have a big weight gap ===")
    for lo in (10, 20, 30, 50):
        s = D[D.listed_lbs_diff.abs() >= lo].copy()
        # orient every row toward the HEAVIER fighter
        flip = s.listed_lbs_diff < 0
        s["p_big"] = np.where(flip, 1 - s.p, s.p)
        s["y_big"] = np.where(flip, 1 - s.y, s.y)
        n = len(s) // 2
        if n < 10:
            print(f"  >= {lo} lb: only {n} fights, skipping"); continue
        act, pred = s.y_big.mean(), s.p_big.mean()
        se = np.sqrt(act * (1 - act) / n) * 100
        line = (f"  >= {lo:>2} lb gap  n={n:>4}  heavier fighter won "
                f"{act*100:.1f}% (+/-{se:.1f})   model said {pred*100:.1f}%")
        if "q" in s.columns and s.q.notna().sum() > 20:
            sq = s.dropna(subset=["q"])
            q_big = np.where(sq.listed_lbs_diff < 0, 1 - sq.q, sq.q)
            line += f"   market said {q_big.mean()*100:.1f}% (n={len(sq)//2})"
        print(line)


# ---------------------------------------------------------------- G
def boost_retrain(X, feats, params, mults=(1, 3, 10, 30), seeds=(7, 13, 21)):
    print("\n=== G. retrain with weight features given more influence ===")
    print("    (XGBoost feature_weights biases column sampling toward them;")
    print("     walk-forward, so every number below is out of sample)")
    fw_base = np.ones(len(feats))
    wmask = np.array([f in WEIGHT_FEATS for f in feats])
    print(f"    boosted columns: {[f for f in feats if f in WEIGHT_FEATS]}")

    orig_fit = A.fit_xgb
    for m in mults:
        fw = fw_base.copy(); fw[wmask] = m
        def fit_xgb(tr, va, fs, ps, seed=7, _fw=fw):
            import xgboost as xgb
            trm = pd.concat([tr, T.mirror(tr, fs)], ignore_index=True)
            vam = pd.concat([va, T.mirror(va, fs)], ignore_index=True)
            mdl = xgb.XGBClassifier(n_estimators=4000, objective="binary:logistic",
                                    eval_metric="logloss", early_stopping_rounds=120,
                                    tree_method="hist", random_state=seed,
                                    monotone_constraints=T.monotone_str(fs),
                                    feature_weights=_fw, **ps)
            mdl.fit(trm[fs], trm["y"], eval_set=[(vam[fs], vam["y"])], verbose=False)
            return mdl
        A.fit_xgb = fit_xgb
        lls, accs = [], []
        for sd in seeds:
            P = wf(X, feats, params, seed=sd)
            y = np.r_[P.y.values, 1 - P.y.values]
            p = np.r_[P.p.values, 1 - P.p.values]
            lls.append(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)))
            accs.append(((p >= .5).astype(int) == y).mean())
        print(f"    weight x{m:<3}  logloss {np.mean(lls):.5f} "
              f"(sd {np.std(lls):.5f})   acc {np.mean(accs)*100:.2f}%")
    A.fit_xgb = orig_fit


def wf(X, feats, params, seed=7, start_year=2018):
    out = []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = F.fit_stack(tr, va, feats, params, seed=seed)
        out.append(pd.DataFrame({"fight_id": te.fight_id.values, "y": te.y.values,
                                 "p": F.stack_predict(S, te)}))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- H
def joint(D):
    print("\n=== H. is Elo over-used at the same moment weight is under-used? ===")
    from scipy.optimize import minimize
    C = D.dropna(subset=["est_fight_night_lbs_diff", "elo_diff", "listed_lbs_diff"]).copy()
    z = logit(C.p.values); y = C.y.values
    cols = ["est_fight_night_lbs_diff", "listed_lbs_diff", "elo_diff"]
    Xm = np.column_stack([C[c].values / C[c].std() for c in cols])

    def nll(k):
        p = np.clip(sig(z + Xm @ k), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    r = minimize(nll, np.zeros(3), method="L-BFGS-B")
    base = log_loss(y, np.clip(sig(z), 1e-9, 1 - 1e-9))
    print(f"    residual correction fitted jointly (per 1 sd):")
    for c, k in zip(cols, r.x):
        print(f"      {c:<28} {k:+.4f}")
    print(f"    logloss {base:.5f} -> {r.fun:.5f} ({r.fun-base:+.5f}) in sample")
    print("    a positive coefficient = the model is not using enough of it;")
    print("    a negative one = it is leaning on it too hard.")


def main():
    X, feats, params = load()
    W = pd.read_csv(os.path.join(CLEAN, "wf_preds_weighttest.csv"), parse_dates=["date"])
    O = pd.read_csv(os.path.join(CLEAN, "odds.csv"))
    W = W.merge(O[["fight_id", "p_market_a"]].rename(columns={"p_market_a": "q"}),
                on="fight_id", how="left")
    m = W.copy(); m["y"] = 1 - m.y; m["p"] = 1 - m.p; m["q"] = 1 - m.q
    for c in ("listed_lbs_diff", "est_fight_night_lbs_diff", "elo_diff"):
        m[c] = -m[c]
    D = pd.concat([W, m], ignore_index=True)

    empirical(D)
    joint(D)

    tr, va, te = T.chrono_split(X)
    S = F.fit_stack(tr, va, feats, params)
    sensitivity(S, te, feats)

    if "--boost" in sys.argv:
        boost_retrain(X, feats, params)


if __name__ == "__main__":
    main()
