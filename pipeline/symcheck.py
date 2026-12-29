"""
Verify the corner-symmetry registry against reality.

Which fighter is "A" is an arbitrary label. Every feature therefore has to be
one of three things when the corners swap: unchanged, negated, or exchanged
with its partner column. featurize.SYMMETRIC / ANTISYM_EXTRA / PAIRED declare
which; this script builds real rows BOTH WAYS on real fighters and checks that
the declaration matches what the code actually does.

Why it exists: the declaration was previously duplicated in train.py and
infer.py and both copies were missing the same three antisymmetric features --
experience_certainty (importance rank 6), momentum_x_youth and
subs_vs_subdefence. Nothing crashed. Training just quietly saw each of those
numbers arguing for both fighters at once, and P(A) + P(B) served as 1.0015.
A hand-maintained list needs a machine to check it.

Run it after touching featurize.py:

    python symcheck.py            # exits non-zero on any mismatch
"""
from __future__ import annotations
import random
import sys

import numpy as np

import featurize as FZ
import infer as I

TOL = 1e-9


def classify(pairs) -> dict:
    """Observed behaviour per column, over many real matchups."""
    stat = {}
    for r1, r2 in pairs:
        for k, v1 in r1.items():
            v2 = r2.get(k)
            if not isinstance(v1, (int, float, np.floating)) or \
               not isinstance(v2, (int, float, np.floating)):
                continue
            v1, v2 = float(v1), float(v2)
            if np.isnan(v1) or np.isnan(v2):
                continue
            d = stat.setdefault(k, {"sym": True, "anti": True, "nz": 0, "n": 0})
            d["n"] += 1
            tol = TOL * max(1.0, abs(v1))
            if abs(v1 - v2) > tol:
                d["sym"] = False
            if abs(v1 + v2) > tol:
                d["anti"] = False
            if abs(v1) > tol:
                d["nz"] += 1
    out = {}
    for k, d in stat.items():
        if d["nz"] == 0 or (d["sym"] and d["anti"]):
            out[k] = "constant"          # all zero: either rule is harmless
        elif d["anti"]:
            out[k] = "anti"
        elif d["sym"]:
            out[k] = "sym"
        else:
            out[k] = "neither"
    return out


def build_pairs(pred: I.Predictor, n: int = 120, seed: int = 0):
    rng = random.Random(seed)
    pool = [f for f in pred.state["fighters"] if f.get("div_ordinal")]
    pairs = []
    for _ in range(n):
        a, b = rng.sample(pool, 2)
        A, B = pred.by_id[a["id"]], pred.by_id[b["id"]]
        ctx = dict(div_ordinal=A.get("div_ordinal"),
                   sched_rounds=rng.choice([3, 5]),
                   is_title=rng.choice([False, True]),
                   is_womens=bool(A.get("is_womens")),
                   is_catchweight=False,
                   altitude_m=rng.choice([0.0, 1600.0, 2240.0]),
                   date="2026-08-29")
        pairs.append((pred.build_row(A, B, ctx), pred.build_row(B, A, ctx)))
    return pairs


def main(models_dir: str = "../api/models") -> int:
    pred = I.Predictor(models_dir)
    pairs = build_pairs(pred)
    obs = classify(pairs)
    paired = {c for p in FZ.PAIRED for c in p}
    in_model = set(pred.feats)

    problems = []
    for k, kind in sorted(obs.items()):
        if k in paired:
            continue
        declared = "anti" if FZ.negates(k) else "sym"
        if kind == "constant":
            continue
        if kind == "neither":
            problems.append((k, "changes in neither a symmetric nor an "
                                "antisymmetric way", declared, kind))
        elif kind != declared:
            problems.append((k, f"declared {declared}, actually {kind}",
                             declared, kind))

    n_anti = sum(1 for v in obs.values() if v == "anti")
    n_sym = sum(1 for v in obs.values() if v == "sym")
    print(f"checked {len(obs)} columns over {len(pairs)} matchups: "
          f"{n_anti} antisymmetric, {n_sym} symmetric, "
          f"{sum(1 for v in obs.values() if v == 'constant')} constant, "
          f"{len(paired)} paired")

    # End-to-end: the whole point of the registry.
    pool = [f for f in pred.state["fighters"] if f.get("div_ordinal")][:2000]
    rng = random.Random(1)
    worst_w, worst_m = 0.0, 0.0
    for _ in range(25):
        a, b = rng.sample(pool, 2)
        A, B = pred.by_id[a["id"]], pred.by_id[b["id"]]
        ctx = dict(div_ordinal=A.get("div_ordinal"), sched_rounds=3, is_title=False,
                   is_womens=bool(A.get("is_womens")), is_catchweight=False,
                   altitude_m=0.0, date="2026-08-29")
        p1 = pred.predict(A, B, ctx)
        p2 = pred.predict(B, A, ctx)
        worst_w = max(worst_w, abs(p1["prob_a"] + p2["prob_a"] - 1.0))
        if p1.get("method") and p2.get("method"):
            worst_m = max(worst_m, max(abs(p1["method"][k] - p2["method"][j])
                                       for k, j in (("a_ko", "b_ko"), ("a_sub", "b_sub"),
                                                    ("a_dec", "b_dec"))))
    print(f"  winner model:  max |P(A beats B) + P(B beats A) - 1| = {worst_w:.2e}")
    print(f"  method model:  max |p(A wins by X) - p'(A wins by X)| = {worst_m:.2e}")

    if problems:
        print(f"\nFAIL -- {len(problems)} column(s) do not match the registry:")
        for k, msg, _, _ in problems:
            print(f"  {k:<34} {msg}   in_model={k in in_model}")
        print("\nFix featurize.SYMMETRIC / ANTISYM_EXTRA / PAIRED, then RETRAIN:"
              " the mirror is part of training, so a stale registry is baked"
              " into the model, not just the serving path.")
        return 1
    if worst_w > 1e-6:
        print("\nFAIL -- the registry agrees but the served probabilities are not "
              "symmetric; look at the calibrator's intercept.")
        return 1
    print("\nOK -- registry matches observed behaviour and serving is symmetric.")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
