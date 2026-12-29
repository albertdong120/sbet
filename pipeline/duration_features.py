"""
Duration-specific feature engineering.

The winner model's matrix is 73 differences, 25 sums and a dozen products. A
difference is the right shape for "who wins" and close to blind for "how long".
Two heavy-handed fighters and two powder-puffs both have ko_rate_diff = 0.

Where a stat has BOTH a diff and a sum we can recover the per-corner values
exactly -- a = (sum + diff)/2, b = (sum - diff)/2 -- and from those build the
shapes that actually describe a pairing:

  max_k   the more extreme of the two   (does EITHER man finish?)
  min_k   the less extreme of the two   (can EITHER man be finished?)
  prod_k  both at once                  (a genuine interaction, not a proxy)
  abs_k   mismatch magnitude            (a big skill gap ends early;
                                         the signed diff cannot say that)

Plus the pairings that decide fights: the best puncher against the worst chin,
the best wrestler against the worst takedown defence. And an as-of-date
division base rate, computed from prior fights only.

Nothing here touches odds or anything that happened inside the fight.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# stats that carry both a _diff and a _sum, so per-corner values are recoverable
RECOVERABLE = ["ko_rate", "sub_rate", "dec_rate", "finish_rate", "r1_finish_rate",
               "late_finish_rate", "ko_loss_rate", "sub_loss_rate", "avg_fight_mins",
               "cardio_ratio", "kd_per15", "kd_taken_per15", "sub_att_per15",
               "td_per15", "ctrl_pct", "damage_taken", "slpm", "sapm",
               "str_def", "td_def"]

# signed diffs whose MAGNITUDE plausibly matters for duration
ABS_OF = ["elo_diff", "elo_str_diff", "elo_grp_diff", "win_pct_diff",
          "avg_opp_elo_diff", "age_diff", "reach_diff", "height_diff",
          "est_fight_night_lbs_diff", "slpm_diff", "td_per15_diff",
          "ctrl_pct_diff", "finish_rate_diff", "n_fights_diff",
          "career_mins_diff", "rel_offense_diff", "rel_defense_diff"]


def corner(d, k):
    """Recover the two per-corner values from the diff and the sum."""
    s, df = d[f"{k}_sum"].values, d[f"{k}_diff"].values
    return (s + df)/2.0, (s - df)/2.0


def add(d: pd.DataFrame, groups=("shape", "matchup", "divrate", "rounds")) -> tuple[pd.DataFrame, list[str]]:
    d = d.copy()
    new: list[str] = []

    def put(name, v):
        d[name] = np.asarray(v, dtype=float)
        new.append(name)

    if "shape" in groups:
        for k in RECOVERABLE:
            if f"{k}_sum" not in d or f"{k}_diff" not in d:
                continue
            a, b = corner(d, k)
            put(f"{k}_max", np.maximum(a, b))
            put(f"{k}_min", np.minimum(a, b))
            put(f"{k}_prod", a*b)
        for c in ABS_OF:
            if c in d:
                put(f"abs_{c}", np.abs(d[c].values))

    if "matchup" in groups:
        # the pairings that actually end fights: best weapon vs worst defence
        def pair(off, dfn, name):
            if f"{off}_sum" not in d or f"{dfn}_sum" not in d:
                return
            oa, ob = corner(d, off)
            da, db = corner(d, dfn)
            # A's weapon against B's weakness, and the reverse; keep the worse case
            put(name, np.maximum(oa*db, ob*da))
            put(name+"_sum", oa*db + ob*da)
        pair("ko_rate", "ko_loss_rate", "power_vs_worst_chin")
        pair("kd_per15", "kd_taken_per15", "kd_vs_worst_chin")
        pair("sub_att_per15", "sub_loss_rate", "subthreat_vs_worst_subdef")
        pair("td_per15", "td_def", "td_vs_worst_tdd")
        pair("slpm", "sapm", "volume_vs_worst_absorb")

        # a wrestler who lands takedowns manufactures decisions; capture the
        # asymmetric version -- one dominant grappler is enough
        if "ctrl_pct_sum" in d and "td_def_sum" in d:
            ca, cb = corner(d, "ctrl_pct")
            ta, tb = corner(d, "td_def")
            put("best_controller_vs_tdd", np.maximum(ca*(1-tb), cb*(1-ta)))
        # both men durable AND neither finishes -> decision machine
        if "finish_rate_sum" in d and "ko_loss_rate_sum" in d:
            fa, fb = corner(d, "finish_rate")
            la, lb = corner(d, "ko_loss_rate")
            put("mutual_durability", (1-np.maximum(fa, fb))*(1-np.maximum(la, lb)))

    if "divrate" in groups:
        # as-of-date division x scheduled-rounds distance rate, prior fights only
        for tgt, nm in (("dist", "divrate_dist"), ("over_25", "divrate_o25")):
            if tgt not in d:
                continue
            key = d.division.astype(str) + "|" + d.sched_rounds.astype(str)
            s = pd.Series(d[tgt].values, index=d.index)
            g = s.groupby(key.values)
            prior = g.transform(lambda x: x.shift(1).expanding().mean())
            cnt = g.transform(lambda x: x.shift(1).expanding().count()).fillna(0)
            glob = s.shift(1).expanding().mean()
            w = cnt/(cnt+25.0)
            put(nm, (w*prior.fillna(0) + (1-w)*glob).fillna(s.mean()).values)

    if "rounds" in groups:
        r = d["sched_rounds"].values.astype(float) if "sched_rounds" in d else None
        if r is not None:
            for k in ("finish_rate_max", "ko_rate_max", "cardio_ratio_min",
                      "avg_fight_mins_min", "late_finish_rate_max"):
                if k in d:
                    put(k+"_x_rounds", d[k].values*r)
    return d, new
