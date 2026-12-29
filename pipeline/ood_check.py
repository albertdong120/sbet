"""
Out-of-distribution guard for hypothetical matchups.

WHY THIS EXISTS
---------------
The model is an interpolator trained on a matchmaker-curated sample. Every
fight in the training data is one a matchmaker actually made: two men in the
same division, of broadly similar standing. It has never seen an unfair fight,
so it cannot price one.

Measured on the training matrix (17,757 fighter-instances, 10,421 bouts):

    listed_lbs_diff   59.0% are EXACTLY 0;  only 3.1% exceed 40 lbs
    |div_move| >= 1    15.3% of fighter-instances
    |div_move| >= 2     0.81%
    |div_move| >= 3     0.03%   <- six instances in the entire dataset

Gradient-boosted trees are piecewise constant: beyond the largest split
threshold ever learned, the prediction is flat. So a three-division jump is
scored identically to a one-division jump -- and moving up ONE division is
genuinely fine, fighters do it and win all the time. The model is not ignoring
the jump. It is capping it at the largest jump it has evidence for.

The demonstration, Ilia Topuria (FW, elo 1670) vs Sean Strickland (MW, 1625),
sweeping only the division the bout happens at:

    115 lbs  P(Topuria) 0.737
    145 lbs             0.696   <- his own division
    185 lbs             0.713
    265 lbs             0.687   <- vs a heavyweight

Five points of movement across 150 pounds, and not even monotonic. For
reference, age_diff alone contributes +0.42 of log-odds in that matchup.

Three compounding causes:

1. NO SIGNAL TO LEARN FROM. See the counts above.
2. NO EXTRAPOLATION. Trees flatline outside their training range.
3. THE SIZE FEATURES ARE WEAK, AND ONE IS BACKWARDS. `est_fight_night_lbs`
   is derived from the DIVISION LIMIT, not the fighter's own body -- it
   assumes a featherweight booked at 185 will weigh in at 185 and rehydrate
   from there. In the sweep above it gets LESS negative from welterweight
   (-10.7) to heavyweight (-8.3): the size disadvantage shrinks as the fight
   gets heavier. That is a real bug, tracked separately.
4. ELO IS DIVISION-BLIND. A featherweight's rating is earned inside a pool of
   featherweights. There is no shared opponent graph between 145 and 185, so a
   45-point Elo edge across three divisions is not the same quantity as a
   45-point edge inside one, and the model treats them identically.

AND THE DATA THAT LOOKS LIKE IT WOULD HELP MAKES IT WORSE. Of 634 bouts with a
30+ lb gap, the heavier fighter wins 57.7% at 30-50 lbs, 48.6% at 50-100, and
20.5% past 100 lbs. That last number is not physics -- it is Royce Gracie and
Keith Hackney beating untrained giants in 1993-95 novelty bouts. Training on it
would teach the model that being much bigger is a disadvantage.

WHAT THIS MODULE DOES
---------------------
It does not correct the probability -- there is no evidence base to correct it
toward, and inventing one would be worse than saying so. It flags the matchup
as outside the model's evidence and reports how far outside, so the caller can
present the number with the honesty it deserves.
"""
from __future__ import annotations

# thresholds are percentiles of the training distribution, not guesses
LIMITS = {
    "div_move":        (1, 2),      # (warn, out-of-range)
    "listed_lbs_diff": (20, 35),    # 13.2% of data exceeds 20; 3.1% exceeds 40
    "height_diff":     (15, 23),    # p1/p99 are -15.2 / +15.2 cm
    "reach_diff":      (18, 26),    # p1/p99 are -17.8 / +20.3 cm
    "age_diff":        (12, 18),    # p1/p99 are -12.3 / +12.5 years
}


def check(features: dict, a_usual_div=None, b_usual_div=None, div_ordinal=None) -> dict:
    """
    Returns {'status': 'in_range'|'sparse'|'extrapolated', 'reasons': [...],
             'confidence_note': str}.

    'sparse'       -- the model has some evidence here, but thin.
    'extrapolated' -- beyond the training range. The trees are returning the
                      value at the edge of their evidence, not a considered
                      answer. Treat the number as a lower bound on uncertainty,
                      not a probability.
    """
    reasons, worst = [], 0

    def grade(name, value, label):
        nonlocal worst
        if value is None or value != value:
            return
        warn, oor = LIMITS[name]
        v = abs(value)
        if v > oor:
            worst = max(worst, 2)
            reasons.append(f"{label} is {v:.0f}, past the {oor} the model has evidence for")
        elif v > warn:
            worst = max(worst, 1)
            reasons.append(f"{label} is {v:.0f}, in a thin part of the training data")

    for f, lab in (("listed_lbs_diff", "listed weight gap (lbs)"),
                   ("height_diff", "height gap (cm)"),
                   ("reach_diff", "reach gap (cm)"),
                   ("age_diff", "age gap (years)")):
        grade(f, features.get(f), lab)

    for mv, who in ((features.get("div_move_a"), "A"), (features.get("div_move_b"), "B")):
        if mv is None or mv != mv:
            continue
        warn, oor = LIMITS["div_move"]
        if abs(mv) > oor:
            worst = max(worst, 2)
            reasons.append(f"fighter {who} is moving {abs(mv):.0f} divisions "
                           f"({'up' if mv > 0 else 'down'}); only 0.03% of training "
                           f"fights involve a move that large")
        elif abs(mv) > warn:
            worst = max(worst, 1)
            reasons.append(f"fighter {who} is moving {abs(mv):.0f} divisions "
                           f"({'up' if mv > 0 else 'down'}); 0.81% of training data")

    status = ("in_range", "sparse", "extrapolated")[worst]
    note = {
        "in_range": "",
        "sparse": "This matchup sits in a thin part of the training data. "
                  "Treat the probability as indicative rather than sharp.",
        "extrapolated": "This matchup is outside the model's evidence. Real "
                        "matchmaking never produces it, so the model has never "
                        "seen one and its trees return the value at the edge of "
                        "their training range. The size and division-jump "
                        "features are effectively capped: a three-division jump "
                        "is scored the same as a one-division jump. Do not read "
                        "this number as a forecast.",
    }[status]
    return {"status": status, "reasons": reasons, "confidence_note": note}


if __name__ == "__main__":
    import os, sys, warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import infer
    P = infer.Predictor(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "api", "models"))
    fs = {f["name"]: f for f in P.state["fighters"]}
    a, b = sys.argv[1] if len(sys.argv) > 1 else "Ilia Topuria", \
           sys.argv[2] if len(sys.argv) > 2 else "Sean Strickland"
    div = float(sys.argv[3]) if len(sys.argv) > 3 else 7.0
    r = P.predict(fs[a], fs[b], {"div_ordinal": div, "sched_rounds": 3, "is_title": 0})
    c = check(r["features"])
    print(f"{a} vs {b} at division {div:.0f}: P({a}) = {r['prob_a']:.3f}")
    print(f"status: {c['status'].upper()}")
    for x in c["reasons"]:
        print(f"  - {x}")
    if c["confidence_note"]:
        print(f"\n{c['confidence_note']}")
