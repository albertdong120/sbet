"""
Walk-forward backtest for the method-of-victory model.

Retrains each January on everything before it and predicts the fights that
follow, exactly as the winner model does. The output feeds method_eval.py,
which scores it against the prop market and against the base rate.

Uses the DEPLOYED METHOD feature list from method_meta.json -- not the winner
model's, which the method model no longer shares. Reading the wrong one would
silently backtest a model without the distance block and report it as this one.
"""
from __future__ import annotations
import json, os, warnings
import pandas as pd

warnings.filterwarnings("ignore")
import method as M

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")


def main():
    feats = json.load(open(os.path.join(MODELS, "method_meta.json")))["features"]
    X = M.load(2010)
    wf = M.walk_forward(X, feats, start_year=2015)
    out = os.path.join(CLEAN, "method_walkforward.csv")
    wf.to_csv(out, index=False)
    print(f"wrote {out}  ({len(wf):,} fights)")


if __name__ == "__main__":
    main()
