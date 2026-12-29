"""
Leave-one-feature-out, walk-forward, for every deployed feature in both models.

ablate.py already does group ablation on a single split. This is the same idea
taken to its honest conclusion: drop ONE feature, retrain the entire
walk-forward, and see what the model loses across every year it would actually
have been used in. It is the only number here that answers "does this feature
earn its place" without a correlated neighbour covering for it on a single
lucky split.

It is also the expensive one -- 116 full walk-forwards, several hours. State is
checkpointed to JSON after every feature, so it resumes where it stopped.

usage: python3 audit_lofo.py winner|method [seed]
"""
from __future__ import annotations
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T, ablate as A, final as F

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def wf_winner(X, feats, params, seed, start_year=2018):
    ys, ps = [], []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        S = F.fit_stack(tr, va, feats, params, seed=seed)
        ys.append(te.y.values); ps.append(F.stack_predict(S, te))
    y, p = np.concatenate(ys), np.concatenate(ps)
    # both corner orderings, as everything else in this repo is scored
    y2 = np.concatenate([y, 1 - y]); p2 = np.concatenate([p, 1 - p])
    return dict(ll=float(log_loss(y2, np.clip(p2, 1e-9, 1 - 1e-9))),
                acc=float(((p2 >= .5) == y2).mean()), n=int(len(y)))


def wf_method(X, feats, seed, start_year=2015):
    import method as M
    ys, ps = [], []
    for yr in range(start_year, int(X.date.dt.year.max()) + 1):
        tr = X[X.date < pd.Timestamp(f"{yr-1}-07-01")]
        va = X[(X.date >= pd.Timestamp(f"{yr-1}-07-01")) & (X.date < pd.Timestamp(f"{yr}-01-01"))]
        te = X[(X.date >= pd.Timestamp(f"{yr}-01-01")) & (X.date < pd.Timestamp(f"{yr+1}-01-01"))]
        if len(te) < 40 or len(va) < 60:
            continue
        m = M.fit(tr, va, feats, seed=seed)
        t = M.tune_temperature(M.predict(m, va, feats), va.mlab.values)
        ys.append(te.mlab.values); ps.append(M.predict(m, te, feats, temp=t))
    y, p = np.concatenate(ys), np.concatenate(ps)
    # mirrored scoring: swap the corner-permuted classes and the label
    import method as M2
    y2 = np.concatenate([y, M2.SWAP[y]])
    p2 = np.concatenate([p, p[:, M2.SWAP]])
    return dict(ll=float(log_loss(y2, p2, labels=list(range(6)))),
                acc=float((p2.argmax(1) == y2).mean()), n=int(len(y)))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "winner"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    state_path = f"/tmp/lofo_{which}_{seed}.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}

    if which == "winner":
        rep = json.load(open(os.path.join(MODELS, "report.json")))
        X = T.load(2010)
        feats = [f for f in rep["features"] if f in X.columns]
        run = lambda fs: wf_winner(X, fs, rep["params"], seed)
    else:
        import method as M
        meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
        X = M.load(2010)
        feats = [f for f in meta["features"] if f in X.columns]
        run = lambda fs: wf_method(X, fs, seed)

    print(f"{which}: {len(feats)} features, seed {seed}, "
          f"{len(state)} already done", flush=True)

    if "__FULL__" not in state:
        t0 = time.time()
        state["__FULL__"] = run(feats)
        json.dump(state, open(state_path, "w"), indent=1)
        print(f"  full model: ll={state['__FULL__']['ll']:.5f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    full = state["__FULL__"]["ll"]

    for i, f in enumerate(feats):
        if f in state:
            continue
        t0 = time.time()
        state[f] = run([c for c in feats if c != f])
        json.dump(state, open(state_path, "w"), indent=1)
        print(f"  [{i+1}/{len(feats)}] drop {f:32s} ll={state[f]['ll']:.5f} "
              f"damage={state[f]['ll']-full:+.5f}  ({time.time()-t0:.0f}s)",
              flush=True)

    rows = [dict(feature=f, ll=v["ll"], damage=v["ll"] - full, acc=v["acc"])
            for f, v in state.items() if f != "__FULL__"]
    R = pd.DataFrame(rows).sort_values("damage", ascending=False)
    out = os.path.join(CLEAN, f"audit_lofo_{which}.csv")
    R.to_csv(out, index=False)
    print(f"\n=== leave-one-out damage, {which} (full model ll {full:.5f}) ===")
    print(R.round(5).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
