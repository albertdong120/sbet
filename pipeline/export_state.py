"""
Freeze the model's view of the world so the API can serve predictions.

Writes api/models/model_state.json:
  fighters[]   current as-of-today feature state, real record, bio, and which
               divisions they have actually competed in
  div_stats    per-division height/reach means, for the frame z-scores
  league       running league averages, needed as shrinkage priors at inference
"""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")

import featurize as FZ
from ratings import build_ratings
from parse import DIVISIONS, DIV_NAMES

ACTIVE_DAYS = 1500          # roughly four years


def j(v):
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if v != v else float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


def main():
    fights = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"]).drop_duplicates("fight_id")
    box = pd.read_csv(f"{CLEAN}/boxscore.csv")
    bios = pd.read_csv(f"{CLEAN}/fighters.csv", parse_dates=["dob"])

    ratings, engines = build_ratings(fights, box, return_engines=True)
    ratings.to_csv(f"{CLEAN}/ratings.csv", index=False)
    _, state, bio, dstat, lg = FZ.build(fights, box, bios, ratings, return_states=True)

    # real records straight off the fight log
    rec = {}
    for r in fights.itertuples(index=False):
        for who, side in ((r.fighter_a, "a"), (r.fighter_b, "b")):
            d = rec.setdefault(who, {"w": 0, "l": 0, "d": 0, "nc": 0, "last": None,
                                     "ufc": 0, "womens": 0, "bouts": 0})
            d["bouts"] += 1
            d["ufc"] += 1 if r.promotion == "UFC" else 0
            d["womens"] += 1 if r.is_womens else 0
            if r.is_nc:      d["nc"] += 1
            elif r.is_draw:  d["d"] += 1
            elif r.winner == side: d["w"] += 1
            elif r.winner in ("a", "b"): d["l"] += 1
            if d["last"] is None or r.date > d["last"]:
                d["last"] = r.date

    today = pd.Timestamp(fights.date.max())
    name_of = dict(zip(bios.fighter_id, bios.name))

    out = []
    for fid, st in state.items():
        if st.n == 0:
            continue
        r = rec.get(fid, {})
        if r.get("last") is None or (today - r["last"]).days > ACTIVE_DAYS:
            continue
        s = st.read(today, lg)
        for tag, eng in engines.items():
            snap = eng.snapshot(fid, today)
            s[f"elo{tag}"] = snap["elo"]
            s[f"elo_peak{tag}"] = snap["elo_peak"]
            s[f"elo_trend{tag}"] = snap["elo"] - snap["elo_3ago"]

        b = bio.loc[fid] if fid in bio.index else None
        g = lambda k: (float(b[k]) if b is not None and pd.notna(b[k]) else None)
        counts = {str(float(k)): int(v) for k, v in st.div_counts.items()}
        usual = max(counts, key=counts.get) if counts else None

        out.append({
            "id": fid,
            "name": name_of.get(fid, fid),
            "record": f"{r.get('w',0)}-{r.get('l',0)}-{r.get('d',0)}"
                      + (f" ({r['nc']} NC)" if r.get("nc") else ""),
            "wins": r.get("w", 0), "losses": r.get("l", 0),
            "n_fights": int(st.n), "n_ufc": int(st.n_ufc), "n_pre_ufc": int(st.n_pre),
            "last_fight": j(r.get("last")),
            "div_ordinal": float(usual) if usual else None,
            "div_counts": counts,
            "is_womens": bool(r.get("bouts") and r.get("womens", 0) * 2 > r["bouts"]),
            "height_cm": g("height_cm"), "reach_cm": g("reach_cm"),
            "listed_lbs": g("listed_lbs"),
            "stance": str(b["stance"]) if b is not None else "Unknown",
            "dob": j(b["dob"]) if (b is not None and pd.notna(b["dob"])) else None,
            "state": {k: j(v) for k, v in s.items()},
        })

    out.sort(key=lambda x: x["name"])

    ds = {}
    for idx, row in dstat.iterrows():
        ds[str(float(idx))] = {
            "height_mean": j(row[("height_cm", "mean")]),
            "height_std": j(row[("height_cm", "std")]),
            "reach_mean": j(row[("reach_cm", "mean")]),
            "reach_std": j(row[("reach_cm", "std")]),
        }

    payload = {
        "generated_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_through": j(today),
        "n_fighters": len(out),
        "div_stats": ds,
        "divisions": {str(float(o)): n for o, n in DIV_NAMES.items()},
        "div_limits": {str(float(o)): lim for _, (o, lim, w) in DIVISIONS.items()},
        "league": {"slpm": lg.slpm, "str_acc": lg.str_acc, "td_acc": lg.td_acc,
                   "ctrl_pct": lg.ctrl_pct, "kd15": lg.kd15, "sub15": lg.sub15},
        "fighters": out,
    }
    os.makedirs(MODELS, exist_ok=True)
    with open(f"{MODELS}/model_state.json", "w") as fh:
        json.dump(payload, fh)
    print(f"wrote model_state.json  fighters={len(out)}  through {payload['data_through']}")


if __name__ == "__main__":
    main()
