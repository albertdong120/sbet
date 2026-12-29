"""
Train the serving heads for the duration model and export them.

Four heads over one feature row:
  duration_bucket.json  5-class round distribution: R1 / R2 / R3 / R4-5 / decision
  duration_dist.json    binary, goes the distance
  duration_o15.json     binary, over 1.5 rounds  (past 7:30)
  duration_o25.json     binary, over 2.5 rounds  (past 12:30)

The binaries are trained separately rather than read off the bucket because the
round-total cut falls at the MIDPOINT of a round -- "over 2.5" is 12:30, which
splits the R3 bucket in half. Reading it off the buckets would be wrong for
every fight that ends in the first two and a half minutes of round three.

Rounds-per-head come from the walk-forward average, so the served model is
trained to the same depth the measured one was.
"""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd, xgboost as xgb
import duration as D, duration_train as T, duration_final as DF

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api", "models")
HEADS = [("dist", "duration_dist"), ("over_15", "duration_o15"), ("over_25", "duration_o25")]


def main():
    d, cols = DF.build()
    os.makedirs(MODELS, exist_ok=True)
    meta = {"features": cols, "min_year": DF.MIN_YEAR, "heads": {}}

    for target, fname in HEADS:
        y = d[target].values.astype(float)
        _, rounds = T.walkforward(d, cols, target, seed=0)
        nb = max(int(rounds.mean()), 50)
        dtr = xgb.DMatrix(d[cols].values.astype(np.float32), label=y, feature_names=cols)
        bst = xgb.train(dict(T.BASE, seed=0), dtr, nb)
        bst.save_model(f"{MODELS}/{fname}.json")
        meta["heads"][target] = {"file": f"{fname}.json", "n_rounds": nb,
                                 "base_rate": float(y.mean())}
        print(f"{target:<8} rounds={nb:4d}  base={y.mean():.3f}  -> {fname}.json")

    yb = d.bucket.values.astype(int)
    p = dict(T.BASE); p.update(objective="multi:softprob", eval_metric="mlogloss",
                               num_class=5, seed=0)
    dtr = xgb.DMatrix(d[cols].values.astype(np.float32), label=yb, feature_names=cols)
    nb = meta["heads"]["dist"]["n_rounds"]
    bst = xgb.train(p, dtr, nb)
    bst.save_model(f"{MODELS}/duration_bucket.json")
    meta["heads"]["bucket"] = {"file": "duration_bucket.json", "n_rounds": nb,
                               "classes": ["R1", "R2", "R3", "R4-R5", "decision"],
                               "base_rate": np.bincount(yb, minlength=5).tolist()}
    print(f"bucket   rounds={nb:4d}  -> duration_bucket.json")

    # Empirical end times per bucket, measured rather than assumed. Naive
    # round midpoints (2.5 / 7.5 / 12.5) are biased LOW by 0.16-0.35 min:
    # finishes are not uniform inside a round -- there is a lull in the opening
    # 30 seconds and a flurry before the bell, so the average finish lands
    # about 2.7 minutes in, not 2.5.
    end_times = {}
    for sched in (3.0, 5.0):
        t = d[(d.sched_rounds == sched)]
        fin = t[t.dist == 0]
        row = []
        for r in (1, 2, 3):
            s_ = fin[fin.end_round == r].fight_secs / 60.0
            row.append(float(s_.mean()) if len(s_) >= 30 else (r - 1) * 5 + 2.7)
        s_ = fin[fin.end_round >= 4].fight_secs / 60.0
        row.append(float(s_.mean()) if len(s_) >= 30 else 20.0)
        row.append(sched * 5.0)          # a decision ends exactly at the horn
        end_times[str(sched)] = row
    meta["end_times"] = end_times

    # Share of round-k finishes landing BEFORE the 2:30 mark. Round totals cut
    # at the midpoint of a round, so turning a round distribution into an
    # over/under price needs to know how a round's finishes split around it.
    # Measured, not assumed: it runs 0.43-0.47, not 0.50, because finishes are
    # back-loaded inside a round.
    splits = {}
    for sched in (3.0, 5.0):
        t = d[(d.sched_rounds == sched) & (d.dist == 0)]
        row = []
        for r in range(1, 6):
            s_ = t[t.end_round == r].fight_secs - (r - 1) * 300
            row.append(float((s_ <= 150).mean()) if len(s_) >= 30 else 0.45)
        splits[str(sched)] = row
    meta["within_round_split"] = splits
    print("within-round split (share before 2:30):",
          {k: [round(x, 3) for x in v] for k, v in splits.items()})
    print("empirical bucket end times (min):",
          {k: [round(x, 2) for x in v] for k, v in end_times.items()})

    rep = json.load(open(os.path.join(MODELS, "..", "reports", "duration_report.json")))
    meta["measured"] = {
        "walkforward_dist": rep["walkforward"]["all_years"],
        "vs_market": rep["vs_market"],
        "round_distribution": rep["round_distribution"],
    }
    json.dump(meta, open(f"{MODELS}/duration_meta.json", "w"), indent=1, default=float)
    print(f"wrote duration_meta.json ({len(cols)} features)")


if __name__ == "__main__":
    main()
