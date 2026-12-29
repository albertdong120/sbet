"""
As-of-date feature construction, v2.

ONE PASS, IN DATE ORDER. For every bout we READ both fighters' accumulated
state (which can only contain earlier fights), emit the row, and only then fold
this fight's result in. Leakage is impossible in this shape.

What changed from v1:
  * every rate is recency-weighted and shrunk toward a running league prior
  * opponent-adjusted indices: what a fighter did versus what the opposition
    typically allows
  * KO-recovery features -- the buildable part of "returning from injury"
  * pre-UFC history from PRIDE / Strikeforce / WEC / Invicta
  * bonuses split: individual excellence vs Fight-of-the-Night brawls, which
    mean very different things
  * explicit interactions for cardio x round count and division moves, which
    gradient boosting will not find on its own at this sample size
"""
from __future__ import annotations
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from accum import EW, Rel

HERE = os.path.dirname(__file__)
CLEAN = os.path.join(HERE, "..", "data", "clean")

HALFLIFE = 900.0          # ~2.5 years; tuned in tune_halflife.py
# Measured BMI norms per division (mean, sd) -- used to estimate how much of a
# cut a given frame implies. From the roster, 3,700+ fighters.
DIV_BMI = {1.0: (20.34, 1.20), 2.0: (20.43, 1.05), 3.0: (21.11, 1.23),
           4.0: (21.68, 1.30), 5.0: (22.64, 1.43), 6.0: (23.71, 1.55),
           7.0: (25.08, 1.96), 8.0: (26.80, 1.84), 9.0: (31.48, 3.57)}

# Venue altitude was removed in v2.5. The lookup only ever matched ten cities,
# which came to 189 fights in the whole walk-forward -- far too few to learn
# anything from -- and neither the winner model's selection nor the method
# model's ever kept the column. It was a control that could not move the number,
# so it is gone rather than sitting in the UI implying otherwise.


def num(v, default: float = 0.0) -> float:
    """
    NaN-safe coercion.

    The obvious `float(v or 0.0)` is WRONG and it bit this pipeline twice:
    NaN is truthy in Python, so `float(nan or 0.0)` returns nan, not 0. A
    single missing control-time cell then propagates into a running league
    average and poisons it permanently -- every control feature came out 100%
    NaN before this was fixed.
    """
    if v is None:
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if f != f else f


class League:
    """Running, as-of-date league averages. Used as shrinkage priors."""

    def __init__(self):
        self.sig_l = 0.0; self.mins = 0.0
        self.sig_a_att = 0.0; self.sig_l_of_att = 0.0
        self.td_l = 0.0; self.td_att = 0.0
        self.ctrl = 0.0; self.kd = 0.0; self.sub = 0.0

    def add(self, b, mins):
        g = lambda k: num(b.get(k))
        mins = num(mins)
        self.sig_l += g("sig_l"); self.mins += mins
        self.sig_l_of_att += g("sig_l"); self.sig_a_att += g("sig_a")
        self.td_l += g("td_l"); self.td_att += g("td_a")
        self.ctrl += g("ctrl_secs"); self.kd += g("kd"); self.sub += g("sub_att")

    # Every property falls back to a sane constant rather than ever returning
    # NaN -- these are shrinkage priors, and a NaN prior silently deletes the
    # feature it is applied to.
    @property
    def slpm(self): return num(self.sig_l / self.mins, 3.9) if self.mins > 60 else 3.9
    @property
    def str_acc(self): return num(self.sig_l_of_att / self.sig_a_att, 0.45) if self.sig_a_att > 100 else 0.45
    @property
    def td_acc(self): return num(self.td_l / self.td_att, 0.40) if self.td_att > 50 else 0.40
    @property
    def ctrl_pct(self): return num(self.ctrl / (self.mins * 60), 0.13) if self.mins > 60 else 0.13
    @property
    def kd15(self): return num(self.kd * 15 / self.mins, 0.55) if self.mins > 60 else 0.55
    @property
    def sub15(self): return num(self.sub * 15 / self.mins, 0.55) if self.mins > 60 else 0.55


class FighterState:
    def __init__(self, hl=HALFLIFE):
        # rate accumulators (numerator / exposure)
        self.off = EW(hl)          # sig landed per minute
        self.deff = EW(hl)         # sig absorbed per minute
        self.acc = EW(hl)          # landed / attempted
        self.dfn = EW(hl)          # opp landed / opp attempted  (invert for defense)
        self.td = EW(hl)           # takedowns per 15
        self.tdacc = EW(hl)
        self.tddef = EW(hl)        # opp td landed / opp td attempted
        self.tdabs = EW(hl)        # takedowns conceded per 15
        self.sub = EW(hl)          # sub attempts per 15
        self.ctrl = EW(hl)         # control seconds / fight seconds
        self.ctrlc = EW(hl)        # control conceded
        self.kd = EW(hl)           # knockdowns per 15
        self.kdt = EW(hl)          # knockdowns taken per 15
        self.head = EW(hl); self.body = EW(hl); self.leg = EW(hl)
        self.dist = EW(hl); self.grnd = EW(hl)
        self.r1 = EW(hl); self.r3 = EW(hl)   # output per minute, R1 vs R3+

        # opponent-adjusted indices
        self.rel_off = Rel(hl); self.rel_def = Rel(hl)
        self.rel_td = Rel(hl); self.rel_ctrl = Rel(hl)

        # counts
        self.n = 0; self.n_ufc = 0; self.n_pre = 0
        self.w = 0; self.l = 0
        self.secs = 0.0
        self.ko_w = 0; self.sub_w = 0; self.ko_l = 0; self.sub_l = 0
        self.fin_r1 = 0; self.fin_r3p = 0; self.dist_bouts = 0
        self.title_bouts = 0; self.five_rounders = 0
        self.perf_bonus = 0; self.fotn = 0
        self.results = []; self.opp_elo = []
        self.divs = []; self.div_counts = defaultdict(int)
        self.last_date = None; self.last_was_ko_loss = False
        self.ko_l_dates = []; self.head_absorbed_recent = []
        self.damage_taken = 0.0

    # ------------------------------------------------------------- read
    def read(self, on, lg: League) -> dict:
        if self.n == 0:
            return {"n_fights": 0, "is_debut": 1, "layoff_days": np.nan}

        K_MIN, K_ATT, K_TD = 12.0, 60.0, 25.0
        r = lambda ew, prior, k: ew.rate(on, prior, k)

        last5 = self.results[-5:]
        sw = sl = 0
        for res in reversed(self.results):
            if res == 1 and sl == 0: sw += 1
            elif res == 0 and sw == 0: sl += 1
            else: break

        r1p = r(self.r1, lg.slpm, K_MIN)
        r3p = r(self.r3, lg.slpm, K_MIN)
        opp_acc = r(self.dfn, lg.str_acc, K_ATT)
        opp_tdacc = r(self.tddef, lg.td_acc, K_TD)
        recent_ko = sum(1 for d in self.ko_l_dates if (on - d).days <= 1095)
        ko12 = sum(1 for d in self.ko_l_dates if (on - d).days <= 365)
        ko24 = sum(1 for d in self.ko_l_dates if (on - d).days <= 730)
        since_ko = (on - max(self.ko_l_dates)).days if self.ko_l_dates else 3650
        layoff = (on - self.last_date).days if self.last_date else np.nan

        return {
            "n_fights": self.n, "is_debut": 0,
            "n_ufc": self.n_ufc, "n_pre_ufc": self.n_pre,
            "layoff_days": layoff,
            "career_mins": self.secs / 60.0,
            "win_pct": self.w / self.n,
            "win_pct_l5": sum(last5) / len(last5),
            "win_streak": sw, "loss_streak": sl,
            "avg_opp_elo": float(np.mean(self.opp_elo[-5:])) if self.opp_elo else np.nan,
            "title_bouts": self.title_bouts, "five_rounders": self.five_rounders,

            # striking
            "slpm": r(self.off, lg.slpm, K_MIN),
            "sapm": r(self.deff, lg.slpm, K_MIN),
            "str_acc": r(self.acc, lg.str_acc, K_ATT),
            "str_def": (1 - opp_acc) if opp_acc is not None else None,
            "kd_per15": r(self.kd, lg.kd15, K_MIN),
            "kd_taken_per15": r(self.kdt, lg.kd15, K_MIN),
            "head_share": r(self.head, 0.62, 40.0),
            "body_share": r(self.body, 0.18, 40.0),
            "leg_share": r(self.leg, 0.20, 40.0),
            "dist_share": r(self.dist, 0.70, 40.0),
            "ground_share": r(self.grnd, 0.14, 40.0),

            # grappling
            "td_per15": r(self.td, 1.6, K_MIN),
            "td_acc": r(self.tdacc, lg.td_acc, K_TD),
            "td_def": (1 - opp_tdacc) if opp_tdacc is not None else None,
            "td_absorbed_per15": r(self.tdabs, 1.6, K_MIN),
            "sub_att_per15": r(self.sub, lg.sub15, K_MIN),
            "ctrl_pct": r(self.ctrl, lg.ctrl_pct, 900.0),
            "ctrl_conceded_pct": r(self.ctrlc, lg.ctrl_pct, 900.0),

            # OPPONENT-ADJUSTED -- the headline additions
            "rel_offense": self.rel_off.value(on),
            "rel_defense": self.rel_def.value(on),
            "rel_takedown": self.rel_td.value(on),
            "rel_control": self.rel_ctrl.value(on),

            # durability / finishing
            "finish_rate": (self.ko_w + self.sub_w) / self.n,
            "ko_rate": self.ko_w / self.n, "sub_rate": self.sub_w / self.n,
            "r1_finish_rate": self.fin_r1 / self.n,
            "late_finish_rate": self.fin_r3p / self.n,
            "dec_rate": self.dist_bouts / self.n,
            "ko_loss_rate": self.ko_l / self.n, "sub_loss_rate": self.sub_l / self.n,
            "avg_fight_mins": (self.secs / 60.0) / self.n,
            "cardio_ratio": (r3p / r1p) if (r1p and r3p and r1p > 0) else None,
            "damage_taken": self.damage_taken,

            # KO RECOVERY -- the buildable half of "coming back from injury".
            # Injury type is not recorded anywhere public, but a knockout is,
            # and it is the injury with the best-documented after-effects.
            "ko_last_fight": 1 if self.last_was_ko_loss else 0,
            "ko_losses_12m": ko12, "ko_losses_24m": ko24,
            "ko_losses_3y": recent_ko,
            "days_since_ko_loss": min(since_ko, 3650),
            "head_absorbed_l3": float(sum(self.head_absorbed_recent[-3:])),
            "quick_turnaround_after_ko": (
                1 if (self.last_was_ko_loss and layoff == layoff and layoff < 150) else 0),

            # bonuses, split -- these mean opposite things (see apply())
            "perf_bonus_rate": self.perf_bonus / self.n,
            "fotn_rate": self.fotn / self.n,

            # division history
            "usual_div": float(np.median(self.divs)) if self.divs else np.nan,
            "div_changes": len(set(self.divs)),
        }

    def fights_in_div(self, d) -> int:
        return self.div_counts.get(d, 0)

    # ------------------------------------------------------------ write
    def apply(self, f, own, opp, opp_pre, opp_elo_pre, lg: League):
        g = lambda d, k: num((d or {}).get(k))
        on, secs = f["date"], num(f["fight_secs"])
        mins = secs / 60.0

        self.n += 1
        self.n_ufc += 1 if f["promotion"] == "UFC" else 0
        self.n_pre += 0 if f["promotion"] == "UFC" else 1
        self.secs += secs
        self.results.append(1 if f["won"] else 0)
        self.last_date = on
        if not np.isnan(opp_elo_pre):
            self.opp_elo.append(opp_elo_pre)
        if not np.isnan(f["div_ordinal"]):
            self.divs.append(f["div_ordinal"])
            self.div_counts[f["div_ordinal"]] += 1
        self.title_bouts += 1 if f["is_title"] else 0
        self.five_rounders += 1 if f["sched_rounds"] == 5 else 0
        self.dist_bouts += 1 if f["went_distance"] else 0

        # Fight of the Night is awarded to BOTH fighters for a competitive
        # brawl -- it flags an unpredictable fight, not a dominant one. The
        # other three go to one fighter for finishing someone. Keeping them in
        # a single "bonus rate" would blend two opposite signals.
        bon = str(f.get("bonuses") or "")
        self.fotn += 1 if "Fight of the Night" in bon else 0
        self.perf_bonus += 1 if any(b in bon for b in (
            "Performance of the Night", "Knockout of the Night",
            "Submission of the Night")) else 0

        m, rnd = f["method"], f["end_round"]
        self.last_was_ko_loss = False
        if f["won"]:
            self.w += 1
            if m == "KO": self.ko_w += 1
            elif m == "SUB": self.sub_w += 1
            if m in ("KO", "SUB"):
                if rnd <= 1: self.fin_r1 += 1
                elif rnd >= 3: self.fin_r3p += 1
        else:
            self.l += 1
            if m == "KO":
                self.ko_l += 1; self.ko_l_dates.append(on); self.last_was_ko_loss = True
            elif m == "SUB":
                self.sub_l += 1

        if own is None or mins <= 0:
            return

        sig_l, sig_a = g(own, "sig_l"), g(own, "sig_a")
        o_sig_l, o_sig_a = g(opp, "sig_l"), g(opp, "sig_a")
        td_l, td_a = g(own, "td_l"), g(own, "td_a")
        o_td_l, o_td_a = g(opp, "td_l"), g(opp, "td_a")

        self.off.add(on, sig_l, mins)
        self.deff.add(on, o_sig_l, mins)
        self.acc.add(on, sig_l, sig_a)
        self.dfn.add(on, o_sig_l, o_sig_a)
        self.td.add(on, td_l * 15, mins)
        self.tdacc.add(on, td_l, td_a)
        self.tddef.add(on, o_td_l, o_td_a)
        self.tdabs.add(on, o_td_l * 15, mins)
        self.sub.add(on, g(own, "sub_att") * 15, mins)
        self.ctrl.add(on, g(own, "ctrl_secs"), secs)
        self.ctrlc.add(on, g(opp, "ctrl_secs"), secs)
        self.kd.add(on, g(own, "kd") * 15, mins)
        self.kdt.add(on, g(opp, "kd") * 15, mins)
        if sig_l > 0:
            self.head.add(on, g(own, "head_l"), sig_l)
            self.body.add(on, g(own, "body_l"), sig_l)
            self.leg.add(on, g(own, "leg_l"), sig_l)
            self.dist.add(on, g(own, "dist_l"), sig_l)
            self.grnd.add(on, g(own, "ground_l"), sig_l)
        rf = g(own, "rounds_fought")
        if rf >= 1:
            self.r1.add(on, g(own, "r1_sig_l"), 5.0)
        if rf >= 3:
            self.r3.add(on, g(own, "r3p_sig_l"), max(rf - 2, 1) * 5.0)

        self.damage_taken += o_sig_l
        self.head_absorbed_recent.append(g(opp, "head_l"))

        # ---- opponent adjustment ----------------------------------------
        # `expected` is what an average fighter would have managed against this
        # opponent, using the opponent's PRE-FIGHT defensive profile.
        op = opp_pre or {}
        exp_off = num(op.get("sapm"), lg.slpm) * mins
        exp_def = num(op.get("slpm"), lg.slpm) * mins
        exp_td = (1.0 - num(op.get("td_def"), 1 - lg.td_acc)) * max(td_a, 0.0)
        exp_ctrl = num(op.get("ctrl_conceded_pct"), lg.ctrl_pct) * secs

        self.rel_off.add(on, sig_l, max(exp_off, 1e-6))
        self.rel_def.add(on, max(exp_def, 1e-6), max(o_sig_l, 1e-6))   # higher = better defense
        if td_a > 0:
            self.rel_td.add(on, td_l, max(exp_td, 1e-6))
        self.rel_ctrl.add(on, g(own, "ctrl_secs"), max(exp_ctrl, 1e-6))



# ---------------------------------------------------------------- driver
DIFFABLE = [
    "n_fights", "n_ufc", "n_pre_ufc", "career_mins", "win_pct", "win_pct_l5",
    "win_streak", "loss_streak", "avg_opp_elo", "title_bouts", "five_rounders",
    "layoff_days",
    "slpm", "sapm", "str_acc", "str_def", "kd_per15", "kd_taken_per15",
    "head_share", "body_share", "leg_share", "dist_share", "ground_share",
    "td_per15", "td_acc", "td_def", "td_absorbed_per15", "sub_att_per15",
    "ctrl_pct", "ctrl_conceded_pct",
    "rel_offense", "rel_defense", "rel_takedown", "rel_control",
    "finish_rate", "ko_rate", "sub_rate", "r1_finish_rate", "late_finish_rate",
    "dec_rate", "ko_loss_rate", "sub_loss_rate", "avg_fight_mins",
    "cardio_ratio", "damage_taken",
    "ko_last_fight", "ko_losses_12m", "ko_losses_24m", "ko_losses_3y",
    "days_since_ko_loss", "head_absorbed_l3", "quick_turnaround_after_ko",
    "perf_bonus_rate", "fotn_rate", "div_changes",
]

# Stats that are summed across the two corners rather than subtracted. These
# describe the FIGHT, not either fighter: how likely is this pairing to end
# early, and by what. A difference cannot express "both men hit hard", which is
# the single most predictive thing about whether a bout reaches the judges.
SUMMABLE = [
    "ko_rate", "sub_rate", "dec_rate", "finish_rate", "r1_finish_rate",
    "late_finish_rate", "ko_loss_rate", "sub_loss_rate", "avg_fight_mins",
    "cardio_ratio", "kd_per15", "kd_taken_per15", "sub_att_per15", "td_per15",
    "ctrl_pct", "damage_taken", "slpm", "sapm", "str_def", "td_def",
]

ELO_TAGS = ("", "_str", "_grp")


def _add(a, b):
    """NaN-safe sum. Symmetric under a corner swap, by construction."""
    if a is None or b is None:
        return np.nan
    try:
        if a != a or b != b:
            return np.nan
    except TypeError:
        return np.nan
    return a + b


def _sub(a, b):
    if a is None or b is None:
        return np.nan
    try:
        if a != a or b != b:
            return np.nan
    except TypeError:
        return np.nan
    return a - b


def _mul(a, b):
    if a is None or b is None:
        return np.nan
    try:
        if a != a or b != b:
            return np.nan
    except TypeError:
        return np.nan
    return a * b



# Division norms measured from the roster: mean/sd of height (cm), reach (cm)
# and BMI, used to judge how large a frame is FOR ITS DIVISION.
DIV_FRAME = {
    1.0: (162.6, 5.6, 165.5, 6.6, 20.34, 1.20),
    2.0: (165.5, 5.4, 169.4, 6.6, 20.43, 1.05),
    3.0: (169.0, 5.7, 173.4, 6.9, 21.11, 1.23),
    4.0: (172.4, 5.9, 177.0, 7.1, 21.68, 1.30),
    5.0: (176.4, 6.0, 181.2, 7.2, 22.64, 1.43),
    6.0: (180.0, 6.2, 185.6, 7.5, 23.71, 1.55),
    7.0: (183.4, 6.3, 189.5, 7.7, 25.08, 1.96),
    8.0: (187.0, 6.4, 193.5, 7.9, 26.80, 1.84),
    9.0: (190.5, 7.2, 197.0, 9.0, 31.48, 3.57),
}


def _frame_index(height_cm, reach_cm, lbs, div):
    """
    How large is this fighter's FRAME for the division they are fighting in?

    Height and reach are skeletal -- they do not change with a weight cut -- so
    they say how much body a fighter is squeezing down to the limit. BMI adds
    density on top. Averaged as z-scores against the division's own norms, so
    the same number means the same thing at flyweight and at heavyweight.
    """
    d = DIV_FRAME.get(float(div)) if (div is not None and div == div) else None
    if d is None:
        return np.nan
    hm, hs, rm, rs, bm, bs = d
    parts, wts = [], []
    if height_cm == height_cm and hs > 0:
        parts.append((height_cm - hm) / hs); wts.append(1.0)
    if reach_cm == reach_cm and rs > 0:
        parts.append((reach_cm - rm) / rs); wts.append(1.0)
    if lbs == lbs and height_cm == height_cm and height_cm > 0 and bs > 0:
        bmi = lbs * 703.0 / ((height_cm / 2.54) ** 2)
        parts.append((bmi - bm) / bs); wts.append(0.5)
    if not parts:
        return np.nan
    return float(np.average(parts, weights=wts))


def _est_fight_night(limit, frame_z):
    """
    Estimated cage weight = limit x (1 + rehydration).

    Rehydration runs ~8% for a fighter who barely cuts to ~22% for a severe
    cutter; a 155 lb lightweight with a big frame can step in near 185. The
    frame index picks the point on that range.
    """
    if limit is None or limit != limit or frame_z != frame_z:
        return np.nan
    rehyd = 0.08 + 0.14 / (1.0 + np.exp(-frame_z))
    return float(limit * (1.0 + rehyd))


def _bio(x, k):
    if x is None:
        return np.nan
    try:
        v = x[k]
    except Exception:
        return np.nan
    return float(v) if pd.notna(v) else np.nan


# ---------------------------------------------------------------------------
# CORNER SYMMETRY REGISTRY -- one source of truth.
#
# Which corner is "A" is an arbitrary labelling choice, so every consumer has
# to know, per column, what happens when the corners are swapped:
#
#   SYMMETRIC   value is unchanged        (age_max, sched_rounds, div_ordinal)
#   PAIRED      the two columns exchange  (div_move_a <-> div_move_b)
#   otherwise   value negates             (everything built as f(A,B) - f(B,A))
#
# This used to live as two hand-maintained copies -- one in train.py for the
# training mirror, one in infer.py for the serving swap -- and they were both
# missing the same three columns:
#
#   experience_certainty   (permutation-importance rank 6 of 90)
#   momentum_x_youth
#   subs_vs_subdefence
#
# All three are built as f(A,B) - f(B,A), so they negate; both mirrors left
# them alone. In training that means the augmented mirror row carried the
# ORIGINAL value against the FLIPPED label, so the model was shown the same
# number arguing both ways and learned to distrust a genuinely useful feature.
# At serving it broke the symmetrisation: P(A beats B) + P(B beats A) came out
# at 1.0015 instead of 1.
#
# The registry is now defined once, here, beside the code that creates the
# columns -- and symcheck.py verifies it EMPIRICALLY (build a row both ways on
# real fighters and see what actually happens) rather than trusting this list.
# Add a feature and forget to classify it and symcheck fails loudly.
# ---------------------------------------------------------------------------
SYMMETRIC = {
    "age_max", "stance_mismatch", "sched_rounds", "cut_load_sum",
    "frame_index_sum", "h2h_n", "common_opp_n", "is_catchweight",
    "is_womens", "div_ordinal", "pace_mismatch", "year",
    "grappler_vs_striker", "is_ufc", "ref_stoppage_rate", "is_five_round",
}
# Antisymmetric columns whose NAME does not end in _diff, so they need naming.
ANTISYM_EXTRA = {
    "td_off_vs_def", "str_off_vs_def", "power_vs_chin", "ctrl_vs_tddef",
    "southpaw_diff", "rel_off_vs_rel_def", "cardio_x_rounds",
    "latefinish_x_rounds", "gastank_x_rounds",
    "divmove_x_power", "divmove_x_size", "divmove_x_finish", "h2h_edge",
    "common_opp_mean", "common_opp_sum",
    # --- added after symcheck caught them; see the note above ---
    "experience_certainty", "momentum_x_youth", "subs_vs_subdefence",
}
# Columns that trade places rather than negate.
PAIRED = [("div_move_a", "div_move_b")]


def negates(col: str) -> bool:
    """Does this column flip sign when the corners are swapped?"""
    if col in SYMMETRIC:
        return False
    return col.endswith("_diff") or col in ANTISYM_EXTRA


# ---------------------------------------------------------------------------
# ONE row builder, shared by training and inference.
#
# The previous version kept two copies of this logic -- one in the training
# pass and one in infer.py -- and they drifted. That is how `elo_diff`, the
# second most important feature, ended up silently NaN on every live prediction
# while the backtests looked perfect. There is now exactly one implementation
# and both callers go through it, so that failure cannot recur.
# ---------------------------------------------------------------------------
def make_row(sa: dict, sb: dict, ba, bb, ea: dict, eb: dict, ctx: dict,
             dstat, div_a: dict, div_b: dict, ref_stats=(0, 0),
             h2h=(0, np.nan), common=(0, np.nan, np.nan)) -> dict:
    on = pd.Timestamp(ctx.get("date"))
    div = ctx.get("div_ordinal")
    div = float(div) if (div is not None and div == div) else np.nan
    lim = ctx.get("div_limit")
    lim = float(lim) if (lim is not None and lim == lim) else np.nan
    sched = ctx.get("sched_rounds") or 3

    row: dict = {}
    for k in DIFFABLE:
        row[f"{k}_diff"] = _sub(sa.get(k), sb.get(k))
    # SUMS, not differences.
    #
    # Almost every feature in this table is f(A) - f(B), which is the right
    # shape for "who wins" and the WRONG shape for "how does it end". Whether a
    # fight gets finished depends on both men added together: two heavy-handed
    # fighters with poor chins produce a knockout regardless of which one lands
    # first, and their difference is zero. These sums are what the method model
    # needs and the winner model is free to ignore.
    for k in SUMMABLE:
        row[f"{k}_sum"] = _add(sa.get(k), sb.get(k))

    for tag in ELO_TAGS:
        row[f"elo{tag}_diff"] = _sub(ea.get(f"elo{tag}"), eb.get(f"elo{tag}"))
        row[f"elo_peak{tag}_diff"] = _sub(ea.get(f"elo_peak{tag}"), eb.get(f"elo_peak{tag}"))
        row[f"elo_trend{tag}_diff"] = _sub(
            _sub(ea.get(f"elo{tag}"), ea.get(f"elo_3ago{tag}")),
            _sub(eb.get(f"elo{tag}"), eb.get(f"elo_3ago{tag}")))

    # ---- physical ---------------------------------------------------------
    def age(x):
        if x is None:
            return np.nan
        try:
            d = x["dob"]
        except Exception:
            return np.nan
        return (on - pd.Timestamp(d)).days / 365.25 if pd.notna(d) else np.nan

    aa, ab_ = age(ba), age(bb)
    row["age_diff"] = _sub(aa, ab_)
    row["age_max"] = (np.nanmax([aa, ab_]) if not (aa != aa and ab_ != ab_) else np.nan)
    ha, hb = _bio(ba, "height_cm"), _bio(bb, "height_cm")
    ra, rb = _bio(ba, "reach_cm"), _bio(bb, "reach_cm")
    row["height_diff"] = _sub(ha, hb)
    row["reach_diff"] = _sub(ra, rb)

    # ---- weight and division ---------------------------------------------
    la, lb = _bio(ba, "listed_lbs"), _bio(bb, "listed_lbs")
    row["listed_lbs_diff"] = _sub(la, lb)

    # AUDIT FIX. The old `size_for_div_diff` was (la - lim) - (lb - lim). The
    # division limit cancels, so it was ALGEBRAICALLY IDENTICAL to
    # listed_lbs_diff -- the audit caught it at r = 1.0000. It carried none of
    # the "how big is he for this weight class" meaning it was supposed to.
    #
    # The information that does NOT cancel is how much cutting is happening in
    # the bout overall (a symmetric quantity), and how big the walk-around gap
    # is relative to the division rather than in absolute pounds -- ten pounds
    # means far more at 125 than at 265.
    row["cut_load_sum"] = ((la - lim) + (lb - lim)) if (lim == lim and la == la and lb == lb) else np.nan

    # cut_load_max was r=0.81 with cut_load_sum and its outcome correlation was
    # 0.003 -- pure noise. Dropped.

    # ---- estimated fight-night size -------------------------------------
    # Fight-night (rehydrated) weight is not published by anyone, and 63.5% of
    # fighters have a listed weight exactly equal to their division limit -- so
    # "walk-around weight" here is largely a restatement of which division they
    # compete in.
    #
    # What IS measurable is FRAME. Height and reach are skeletal dimensions
    # that do not move with a weight cut, so a fighter who is long-framed for
    # the division is carrying more mass and rehydrates further. Documented
    # rehydration in combat sports runs from roughly 8% for a light cutter to
    # 20%+ for a severe one -- a lightweight weighing in at 155 can step in the
    # cage near 185.
    frame_a = _frame_index(ha, ra, la, div)
    frame_b = _frame_index(hb, rb, lb, div)
    # frame_index_diff measured r=0.971 against the fight-night estimate below
    # (the estimate is a monotone transform of it), so only the estimate --
    # the interpretable form, in pounds -- is kept. The SUM is genuinely new:
    # it says how much total rehydrated mass is in the cage, and correlates
    # only 0.36 with anything else.
    row["frame_index_sum"] = (frame_a + frame_b) \
        if (frame_a == frame_a and frame_b == frame_b) else np.nan

    fn_a = _est_fight_night(lim, frame_a)
    fn_b = _est_fight_night(lim, frame_b)
    row["est_fight_night_lbs_diff"] = _sub(fn_a, fn_b)
    # A "rehydration gap" per fighter (fn - limit) was tried and dropped: the
    # limit is shared, so differencing cancels it and the column came out
    # r=1.0000 against the estimate above. Same trap as the old
    # size_for_div_diff. The sum version is r=0.94 with div_ordinal, i.e.
    # mostly just "which division", so that went too.

    mv_a = _sub(div, sa.get("usual_div")) if div == div else np.nan
    mv_b = _sub(div, sb.get("usual_div")) if div == div else np.nan
    row["div_move_a"], row["div_move_b"] = mv_a, mv_b
    row["div_move_diff"] = _sub(mv_a, mv_b)

    key = str(float(div)) if div == div else None
    na = float(div_a.get(key, 0)) if key else np.nan
    nb = float(div_b.get(key, 0)) if key else np.nan
    row["div_exp_diff"] = _sub(na, nb)
    row["div_debut_diff"] = _sub(1.0 if na == 0 else 0.0, 1.0 if nb == 0 else 0.0) \
        if key else np.nan

    # Moving up blunts your power and size edge; moving down amplifies both.
    # Written per fighter and THEN differenced -- multiplying two already
    # antisymmetric terms would yield a symmetric feature, which is not the
    # effect being described.
    row["divmove_x_power"] = _sub(_mul(mv_a, sa.get("kd_per15")),
                                  _mul(mv_b, sb.get("kd_per15")))
    row["divmove_x_size"] = _sub(_mul(mv_a, (la - lim) if lim == lim else np.nan),
                                 _mul(mv_b, (lb - lim) if lim == lim else np.nan))
    # (this one does NOT cancel -- mv_a and mv_b differ per fighter)
    row["divmove_x_finish"] = _sub(_mul(mv_a, sa.get("finish_rate")),
                                   _mul(mv_b, sb.get("finish_rate")))

    # AUDIT FIX. The old frame z-scores correlated 0.993 and 0.998 with plain
    # height_diff / reach_diff -- subtracting a per-division constant from both
    # sides cancels it, leaving a rescaled copy of the raw difference. Two
    # near-identical columns cost variance and buy nothing.
    #
    # What actually differs by division is how much a given edge is WORTH: four
    # inches of reach is a bigger deal at flyweight than at heavyweight. So
    # scale the advantage by the division's own spread instead.
    if div == div and dstat is not None and div in getattr(dstat, "index", []):
        # Measured r = 0.998 / 0.993 against the raw differences -- the
        # per-division spread barely varies, so scaling by it does not create a
        # new feature. Keeping only the raw differences; the redundant copies
        # cost variance and buy nothing. The genuinely division-dependent
        # signals that DO survive are cut_load_* and divmove_x_size above.
        pass

    st_a = str(ba["stance"]) if ba is not None else "Unknown"
    st_b = str(bb["stance"]) if bb is not None else "Unknown"
    south = lambda s: 1 if s == "Southpaw" else 0
    row["southpaw_diff"] = south(st_a) - south(st_b)
    row["stance_mismatch"] = int(south(st_a) != south(st_b)
                                 and "Unknown" not in (st_a, st_b))

    # ---- matchup crosses --------------------------------------------------
    cross = lambda ka, kb: _sub(_sub(sa.get(ka), sb.get(kb)), _sub(sb.get(ka), sa.get(kb)))
    row["td_off_vs_def"] = cross("td_acc", "td_def")
    row["str_off_vs_def"] = cross("str_acc", "str_def")
    row["power_vs_chin"] = _sub(_mul(sa.get("kd_per15"), sb.get("ko_loss_rate")),
                                _mul(sb.get("kd_per15"), sa.get("ko_loss_rate")))
    # the submission analogue of power-vs-chin: does A attack the way B breaks?
    row["subs_vs_subdefence"] = _sub(_mul(sa.get("sub_att_per15"), sb.get("sub_loss_rate")),
                                     _mul(sb.get("sub_att_per15"), sa.get("sub_loss_rate")))
    # rating certainty: an established fighter against an unknown quantity.
    # Elo says WHERE a fighter sits; fight count says how much to trust it.
    row["experience_certainty"] = _sub(
        _mul(ea.get("elo"), np.log1p(sa.get("n_fights") or 0)),
        _mul(eb.get("elo"), np.log1p(sb.get("n_fights") or 0)))
    # Trajectory, not level: a rising 27-year-old and a fading 35-year-old can
    # sit at the same Elo and be nothing alike. The youth weight says an
    # improving young fighter is likelier to keep improving than an improving
    # veteran is -- a 34-year-old on a heater is usually near his ceiling.
    #
    # NOTE: this used to read `_mul(trend_a, -1.0 if False else 1.0)`. The
    # youth term was never applied, so the column was bit-for-bit identical to
    # elo_trend_diff (max |difference| over 8,497 fights: exactly 0.0) -- a
    # duplicate feature dressed up as an interaction. Caught by the redundancy
    # audit after symcheck.py flagged its mirror handling.
    def _youth(age):
        # 1.0 at 25 and below, falling to 0 by 40; NaN age -> no opinion.
        return np.nan if (age is None or age != age) else \
            float(np.clip((40.0 - float(age)) / 15.0, 0.0, 1.0))
    row["momentum_x_youth"] = _sub(
        _mul(_sub(ea.get("elo"), ea.get("elo_3ago")), _youth(aa)),
        _mul(_sub(eb.get("elo"), eb.get("elo_3ago")), _youth(ab_)))
    row["ctrl_vs_tddef"] = _sub(_mul(sa.get("ctrl_pct"), sb.get("td_absorbed_per15")),
                                _mul(sb.get("ctrl_pct"), sa.get("td_absorbed_per15")))
    row["rel_off_vs_rel_def"] = _sub(_sub(sa.get("rel_offense"), sb.get("rel_defense")),
                                     _sub(sb.get("rel_offense"), sa.get("rel_defense")))
    row["grappler_vs_striker"] = _mul(_sub(sa.get("td_per15"), sa.get("slpm")),
                                      _sub(sb.get("slpm"), sb.get("td_per15")))
    pm = _sub(sa.get("slpm"), sb.get("slpm"))
    row["pace_mismatch"] = abs(pm) if pm == pm else np.nan

    # ---- context, and cardio x rounds -------------------------------------
    # sched_rounds and is_five_round were r=0.991 duplicates; keep one.
    row["sched_rounds"] = float(sched)
    row["is_catchweight"] = int(bool(ctx.get("is_catchweight")))
    row["is_womens"] = int(bool(ctx.get("is_womens")))
    row["div_ordinal"] = div
    row["year"] = float(on.year)
    row["is_ufc"] = 1 if ctx.get("promotion", "UFC") == "UFC" else 0

    # Bad cardio should cost more over 25 minutes than over 15. Both terms
    # exist separately, but at this sample size the trees will not find the
    # interaction on their own, so it is handed to them explicitly.
    five = 1.0 if sched == 5 else 0.0
    cr = row.get("cardio_ratio_diff")
    row["cardio_x_rounds"] = (cr * five) if cr == cr else np.nan
    lf = row.get("late_finish_rate_diff")
    row["latefinish_x_rounds"] = (lf * five) if lf == lf else np.nan
    cm = row.get("career_mins_diff")
    row["gastank_x_rounds"] = (cm / 60.0 * five) if cm == cm else np.nan

    # ---- distance: how much longer is there to finish? --------------------
    #
    # This is the block that makes a 5-rounder look different from a 3-rounder.
    # Measured over 2010+, championship distance shifts the outcome mix hard:
    #
    #     3 rounds   49.1% decision   31.6% KO   19.3% submission
    #     5 rounds   40.2% decision   43.1% KO   16.7% submission
    #
    # and among NON-title five-rounders (which removes the "elite matchup"
    # confound) the decision rate falls all the way to 36.9% with 47.5% KO.
    # Ten extra minutes is two more rounds of accumulated damage against a
    # tiring opponent, and that is where late stoppages come from.
    #
    # Note what this does NOT change: WHO wins. Measured on the walk-forward,
    # the calibration slope is 1.054 over three rounds and 0.895 over five,
    # confidence intervals overlapping -- championship distance does not
    # reliably amplify the favourite's edge. So distance belongs here, in the
    # method model, and the winner model is free to keep ignoring it.
    extra = (float(sched) - 3.0) / 2.0          # 0 for a 3-rounder, 1 for five
    row["extra_rounds"] = extra
    row["max_minutes"] = float(sched) * 5.0
    # Symmetric finish pressure: both men's finishing against both men's
    # vulnerability. Antisymmetric versions of these already exist
    # (power_vs_chin, subs_vs_subdefence) and answer a different question --
    # who finishes whom, rather than whether anyone does.
    ko_press = _add(_mul(sa.get("ko_rate"), sb.get("ko_loss_rate")),
                    _mul(sb.get("ko_rate"), sa.get("ko_loss_rate")))
    sub_press = _add(_mul(sa.get("sub_att_per15"), sb.get("sub_loss_rate")),
                     _mul(sb.get("sub_att_per15"), sa.get("sub_loss_rate")))
    row["ko_pressure"] = ko_press
    row["sub_pressure"] = sub_press
    row["ko_pressure_x_rounds"] = (ko_press * extra) if ko_press == ko_press else np.nan
    row["sub_pressure_x_rounds"] = (sub_press * extra) if sub_press == sub_press else np.nan
    fr = row.get("finish_rate_sum")
    row["finish_rate_x_rounds"] = (fr * extra) if fr == fr else np.nan
    lfs = row.get("late_finish_rate_sum")
    row["latefinish_sum_x_rounds"] = (lfs * extra) if lfs == lfs else np.nan
    crs = row.get("cardio_ratio_sum")
    row["cardio_sum_x_rounds"] = (crs * extra) if crs == crs else np.nan

    fs, nb_ = ref_stats
    row["ref_stoppage_rate"] = (fs / nb_) if nb_ and nb_ >= 20 else np.nan

    # ---- fight-graph features -------------------------------------------
    row["h2h_n"] = float(h2h[0])
    row["h2h_edge"] = h2h[1]
    row["common_opp_n"] = float(common[0])
    row["common_opp_mean"] = common[1]
    row["common_opp_sum"] = common[2]
    return row


def _h2h_common(hist, a, b):
    """
    Two features that use the fight graph rather than either fighter's own
    averages.

    HEAD TO HEAD: if they have met before, the prior result is among the most
    predictive single facts available -- styles make fights, and a matchup that
    went one way once tends to go the same way again.

    COMMON OPPONENTS: if A beat X and B lost to X, that is direct comparative
    evidence that no per-fighter average captures. It is the standard way
    humans compare fighters who have never met, and nothing else in the feature
    set expresses it.

    Both are computed only from bouts that already happened.
    """
    ha, hb = hist.get(a, {}), hist.get(b, {})
    prior = ha.get(b, [])
    h2h_n = len(prior)
    h2h_edge = (sum(prior) / h2h_n * 2 - 1) if h2h_n else np.nan

    common = set(ha) & set(hb) - {a, b}
    if not common:
        return h2h_n, h2h_edge, 0, np.nan, np.nan
    diffs = []
    for x in common:
        ra = sum(ha[x]) / len(ha[x])
        rb = sum(hb[x]) / len(hb[x])
        diffs.append(ra - rb)
    return (h2h_n, h2h_edge, len(common), float(np.mean(diffs)),
            float(np.sum(diffs)))


def build(fights, box, fighters, ratings, return_states=False):
    fights = fights.sort_values(["date", "fight_id"]).reset_index(drop=True)
    fights = fights.merge(ratings, on="fight_id", how="left")

    bx = {(r.fight_id, r.fighter_id): r._asdict() for r in box.itertuples(index=False)}
    bio = fighters.drop_duplicates("fighter_id").set_index("fighter_id")

    long = pd.concat([
        fights[["fighter_a", "div_ordinal"]].rename(columns={"fighter_a": "fid"}),
        fights[["fighter_b", "div_ordinal"]].rename(columns={"fighter_b": "fid"})])
    md = long.dropna().groupby("fid").div_ordinal.median()
    dstat = (bio.join(md.rename("md")).groupby("md")[["height_cm", "reach_cm"]]
                .agg(["mean", "std"]))

    state = defaultdict(FighterState)
    lg = League()
    ref_stop = defaultdict(lambda: [0, 0])
    hist: dict = defaultdict(dict)          # fighter -> opponent -> [results]
    rows = []

    for f in fights.itertuples(index=False):
        d = f._asdict()
        a, b, on = d["fighter_a"], d["fighter_b"], d["date"]
        sa, sb = state[a].read(on, lg), state[b].read(on, lg)
        ref = str(d.get("referee") or "")

        ea = {}
        eb = {}
        for t in ELO_TAGS:
            ea[f"elo{t}"] = d[f"a_elo{t}"]
            ea[f"elo_peak{t}"] = d[f"a_elo_peak{t}"]
            ea[f"elo_3ago{t}"] = d[f"a_elo_3ago{t}"]
            eb[f"elo{t}"] = d[f"b_elo{t}"]
            eb[f"elo_peak{t}"] = d[f"b_elo_peak{t}"]
            eb[f"elo_3ago{t}"] = d[f"b_elo_3ago{t}"]

        ctx = {"date": on, "div_ordinal": d["div_ordinal"], "div_limit": d["div_limit"],
               "sched_rounds": d["sched_rounds"], "is_title": d["is_title"],
               "is_catchweight": d["is_catchweight"], "is_womens": d["is_womens"],
               "location": d["location"], "promotion": d["promotion"], "referee": ref}

        row = {"fight_id": d["fight_id"], "date": on, "fighter_a": a, "fighter_b": b,
               "division": d["division"], "winner": d["winner"], "promotion": d["promotion"]}
        h2h_n, h2h_edge, co_n, co_mean, co_sum = _h2h_common(hist, a, b)
        row.update(make_row(
            sa, sb,
            bio.loc[a] if a in bio.index else None,
            bio.loc[b] if b in bio.index else None,
            ea, eb, ctx, dstat,
            {str(float(k)): v for k, v in state[a].div_counts.items()},
            {str(float(k)): v for k, v in state[b].div_counts.items()},
            tuple(ref_stop[ref]),
            h2h=(h2h_n, h2h_edge), common=(co_n, co_mean, co_sum)))
        rows.append(row)

        # ================ only now is the result allowed in =================
        if d["winner"] not in ("a", "b"):
            continue
        oa, ob = bx.get((d["fight_id"], a)), bx.get((d["fight_id"], b))
        base = {k: d[k] for k in ("date", "fight_secs", "method", "end_round",
                                  "is_title", "sched_rounds", "went_distance",
                                  "div_ordinal", "promotion", "bonuses")}
        state[a].apply({**base, "won": d["winner"] == "a"}, oa, ob, sb, d["b_elo"], lg)
        state[b].apply({**base, "won": d["winner"] == "b"}, ob, oa, sa, d["a_elo"], lg)
        for bb_ in (oa, ob):
            if bb_:
                lg.add(bb_, num(d["fight_secs"]) / 60.0)
        ref_stop[ref][0] += 1 if d["is_finish"] else 0
        ref_stop[ref][1] += 1
        hist[a].setdefault(b, []).append(1 if d["winner"] == "a" else 0)
        hist[b].setdefault(a, []).append(1 if d["winner"] == "b" else 0)

    out = pd.DataFrame(rows)
    if return_states:
        return out, state, bio, dstat, lg
    return out


if __name__ == "__main__":
    fights = pd.read_csv(f"{CLEAN}/fights.csv", parse_dates=["date"]).drop_duplicates("fight_id")
    box = pd.read_csv(f"{CLEAN}/boxscore.csv")
    fighters = pd.read_csv(f"{CLEAN}/fighters.csv", parse_dates=["dob"])
    from ratings import build_ratings
    print("ratings ...")
    ratings = build_ratings(fights, box)
    ratings.to_csv(f"{CLEAN}/ratings.csv", index=False)
    print("features ...")
    X = build(fights, box, fighters, ratings)
    X.to_csv(f"{CLEAN}/features.csv", index=False)
    print("features", X.shape)
