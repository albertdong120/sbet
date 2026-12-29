"""
Raw archive -> clean, typed, analysis-ready tables.

SOURCE: a ufcstats scrape keyed on stable fighter ids. Two things this gives us
that a name-keyed scrape cannot:

  1. Fighter identity. There are eight name collisions in the roster, including
     TWO ACTIVE Bruno Silvas (185 lb and 125 lb) and two Jean Silvas (160 and
     145). Joining on names silently merges their careers, which corrupts every
     rolling statistic for all four. Everything here keys on fighter_id.

  2. Pre-UFC history. The archive carries PRIDE, Strikeforce, WEC and Invicta
     cards -- ~2,550 extra bouts. Fighters who came in through those promotions
     stop being blank slates.

Outputs to data/clean/:
  fights.csv    one row per bout
  rounds.csv    one row per fighter per round
  boxscore.csv  one row per fighter per bout
  fighters.csv  one row per fighter
"""
from __future__ import annotations
import os
import re
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
RAW = os.path.join(HERE, "..", "data", "raw")
CLEAN = os.path.join(HERE, "..", "data", "clean")

# ------------------------------------------------------------- primitives
def _mmss(s: pd.Series) -> pd.Series:
    ext = s.fillna("").astype(str).str.strip().str.extract(r"^(\d+):(\d{1,2})$")
    return pd.to_numeric(ext[0], errors="coerce") * 60 + pd.to_numeric(ext[1], errors="coerce")


def _height_cm(s: pd.Series) -> pd.Series:
    ext = s.fillna("").astype(str).str.extract(r"(\d+)'\s*(\d+)\"")
    return (pd.to_numeric(ext[0], errors="coerce") * 12
            + pd.to_numeric(ext[1], errors="coerce")) * 2.54


# ------------------------------------------------------------ weight class
DIVISIONS = {
    "Women's Strawweight": (1, 115, True),
    "Women's Flyweight": (2, 125, True),
    "Women's Bantamweight": (3, 135, True),
    "Women's Featherweight": (4, 145, True),
    "Strawweight": (1, 115, False),
    "Flyweight": (2, 125, False),
    "Bantamweight": (3, 135, False),
    "Featherweight": (4, 145, False),
    "Lightweight": (5, 155, False),
    "Super Welterweight": (6, 165, False),
    "Welterweight": (6, 170, False),
    "Middleweight": (7, 185, False),
    "Light Heavyweight": (8, 205, False),
    "Cruiserweight": (8, 205, False),
    "Heavyweight": (9, 265, False),
}
DIV_NAMES = {1: "Strawweight", 2: "Flyweight", 3: "Bantamweight", 4: "Featherweight",
             5: "Lightweight", 6: "Welterweight", 7: "Middleweight",
             8: "Light Heavyweight", 9: "Heavyweight"}


def parse_weightclass(raw) -> dict:
    s = str(raw or "").strip()
    out = dict(division=None, div_ordinal=np.nan, div_limit=np.nan, is_womens=False,
               is_catchweight="Catch" in s, is_openweight="Open" in s,
               is_tournament="Tournament" in s)
    cleaned = (s.replace("UFC ", "").replace("Interim ", "").replace("Title ", "")
                .replace("Bout", "").replace("Tournament", "").strip())
    for name in sorted(DIVISIONS, key=len, reverse=True):
        if name in cleaned:
            o, lim, w = DIVISIONS[name]
            out.update(division=name, div_ordinal=o, div_limit=lim, is_womens=w)
            break
    return out


METHOD_MAP = [("Decision - Unanimous", "DEC_U"), ("Decision - Split", "DEC_S"),
              ("Decision - Majority", "DEC_M"), ("KO/TKO", "KO"),
              ("TKO - Doctor's Stoppage", "KO"), ("Submission", "SUB"),
              ("DQ", "DQ"), ("Overturned", "NC"), ("Could Not Continue", "NC"),
              ("Other", "NC")]


def norm_method(raw) -> str:
    s = str(raw or "").strip()
    for needle, code in METHOD_MAP:
        if s.startswith(needle):
            return code
    return "OTHER"


def sched_rounds(fmt) -> float:
    m = re.match(r"^(\d+)\s*Rnd", str(fmt or "").strip())
    return float(m.group(1)) if m else np.nan


PROMO_PATTERNS = [("PRIDE", r"^PRIDE|^Pride"), ("Strikeforce", r"^Strikeforce"),
                  ("WEC", r"^WEC"), ("Invicta", r"^Invicta"),
                  ("TUF", r"^The Ultimate Fighter")]


def promotion(name) -> str:
    s = str(name or "")
    for tag, pat in PROMO_PATTERNS:
        if re.search(pat, s):
            return tag
    return "UFC"


# --------------------------------------------------------------------- build
def build():
    ev = pd.read_csv(f"{RAW}/event.csv")
    fi = pd.read_csv(f"{RAW}/fight.csv")
    rd = pd.read_csv(f"{RAW}/round.csv", low_memory=False)
    ft = pd.read_csv(f"{RAW}/fighter.csv")
    bn = pd.read_csv(f"{RAW}/fighter_bonus.csv")

    # ---------------------------------------------------------- fighters
    ft = ft.copy()
    fighters = pd.DataFrame({
        "fighter_id": ft.fighter_id,
        "name": ft.fighter_name.str.strip(),
        "height_cm": _height_cm(ft.height),
        "reach_cm": pd.to_numeric(ft.reach_inches, errors="coerce") * 2.54,
        "listed_lbs": pd.to_numeric(ft.weight_lbs, errors="coerce"),
        "stance": ft.stance.fillna("Unknown").str.strip(),
        "dob": pd.to_datetime(ft.dob, errors="coerce"),
    })

    # ------------------------------------------------------------ events
    ev = ev.copy()
    ev["date"] = pd.to_datetime(ev.date, errors="coerce")
    ev["promotion"] = ev.event_name.map(promotion)
    events = ev[["event_id", "event_name", "date", "location", "promotion"]]

    # ------------------------------------------------------------ fights
    f = fi.merge(events, on="event_id", how="left")
    f = f[f.date.notna()].copy()

    f["fighter_a"] = f.r_id
    f["fighter_b"] = f.b_id
    f["winner"] = np.select(
        [f.winner_id == f.r_id, f.winner_id == f.b_id], ["a", "b"], default=None)
    f["is_draw"] = f.result_status == "draw"
    f["is_nc"] = f.result_status == "no_contest"
    f["method"] = f.method.map(norm_method)
    f["end_round"] = pd.to_numeric(f["round"], errors="coerce")
    f["end_time_secs"] = _mmss(f.time)
    f["sched_rounds"] = f.time_format.map(sched_rounds)
    f["is_title"] = f.title_fight.fillna(0).astype(int).astype(bool)
    f["fight_secs"] = (f.end_round - 1) * 300 + f.end_time_secs
    f["is_finish"] = f.method.isin(["KO", "SUB"])
    f["went_distance"] = f.method.str.startswith("DEC")

    wc = pd.DataFrame(list(f.weight_class.map(parse_weightclass)))
    f = pd.concat([f.reset_index(drop=True), wc], axis=1)

    # bonuses: one flag per fight (both fighters share Fight of the Night)
    bmap = bn.groupby("fight_id").bonus_type.apply(list).to_dict()
    f["bonuses"] = f.fight_id.map(lambda x: ";".join(bmap.get(x, [])))
    f["had_bonus"] = f.bonuses.str.len() > 0

    fights = f[[
        "fight_id", "event_id", "event_name", "date", "location", "promotion",
        "fighter_a", "fighter_b", "winner", "is_draw", "is_nc", "method",
        "end_round", "end_time_secs", "fight_secs", "sched_rounds", "is_finish",
        "went_distance", "division", "div_ordinal", "div_limit", "is_womens",
        "is_title", "is_catchweight", "is_openweight", "referee", "details",
        "bonuses", "had_bonus",
    ]].copy()

    # ------------------------------------------------------------ rounds
    # round.csv is wide (r_* and b_* side by side); melt to one row per fighter.
    rd = rd.copy()
    rd["r_ctrl_secs"] = _mmss(rd.r_ctrl)
    rd["b_ctrl_secs"] = _mmss(rd.b_ctrl)

    STAT = {
        "kd": "kd", "sig_landed": "sig_l", "sig_atmp": "sig_a",
        "total_str_landed": "tot_l", "total_str_atmp": "tot_a",
        "td_success": "td_l", "td_atmp": "td_a", "sub_att": "sub_att",
        "rev": "rev", "ctrl_secs": "ctrl_secs",
        "sig_str_landed_head": "head_l", "sig_str_atmp_head": "head_a",
        "sig_str_landed_body": "body_l", "sig_str_atmp_body": "body_a",
        "sig_str_landed_leg": "leg_l", "sig_str_atmp_leg": "leg_a",
        "sig_str_landed_distance": "dist_l", "sig_str_atmp_distance": "dist_a",
        "sig_str_landed_clinch": "clinch_l", "sig_str_atmp_clinch": "clinch_a",
        "sig_str_landed_ground": "ground_l", "sig_str_atmp_ground": "ground_a",
    }

    frames = []
    for side, opp in (("r", "b"), ("b", "r")):
        cols = {"fight_id": rd.fight_id, "round_no": rd.round_no,
                "fighter_id": rd[f"{side}_id"], "opp_id": rd[f"{opp}_id"]}
        for src, dst in STAT.items():
            c = f"{side}_{src}"
            cols[dst] = pd.to_numeric(rd[c], errors="coerce") if c in rd else np.nan
        frames.append(pd.DataFrame(cols))
    rounds = pd.concat(frames, ignore_index=True)
    rounds = rounds.merge(fights[["fight_id", "date"]], on="fight_id", how="left")

    # ---------------------------------------------------------- boxscore
    num = [c for c in rounds.columns
           if c not in ("fight_id", "round_no", "fighter_id", "opp_id", "date")]
    box = rounds.groupby(["fight_id", "fighter_id"], as_index=False)[num].sum(min_count=1)

    r1 = (rounds[rounds.round_no == 1].groupby(["fight_id", "fighter_id"], as_index=False)
          [["sig_l", "sig_a"]].sum().rename(columns={"sig_l": "r1_sig_l", "sig_a": "r1_sig_a"}))
    r3 = (rounds[rounds.round_no >= 3].groupby(["fight_id", "fighter_id"], as_index=False)
          [["sig_l", "sig_a"]].sum().rename(columns={"sig_l": "r3p_sig_l", "sig_a": "r3p_sig_a"}))
    nr = (rounds.groupby(["fight_id", "fighter_id"], as_index=False)["round_no"]
          .max().rename(columns={"round_no": "rounds_fought"}))
    box = (box.merge(r1, on=["fight_id", "fighter_id"], how="left")
              .merge(r3, on=["fight_id", "fighter_id"], how="left")
              .merge(nr, on=["fight_id", "fighter_id"], how="left"))

    os.makedirs(CLEAN, exist_ok=True)
    fights.to_csv(f"{CLEAN}/fights.csv", index=False)
    rounds.to_csv(f"{CLEAN}/rounds.csv", index=False)
    box.to_csv(f"{CLEAN}/boxscore.csv", index=False)
    fighters.to_csv(f"{CLEAN}/fighters.csv", index=False)
    return fights, rounds, box, fighters


if __name__ == "__main__":
    a, b, c, d = build()
    print(f"fights    {a.shape}  {a.date.min().date()} -> {a.date.max().date()}")
    print(f"rounds    {b.shape}")
    print(f"boxscore  {c.shape}")
    print(f"fighters  {d.shape}")
    print()
    print("by promotion:"); print(a.promotion.value_counts().to_string())
    print(); print("outcomes:", a.winner.value_counts(dropna=False).to_dict())
