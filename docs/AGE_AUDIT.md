# Is the age gap over-weighted?

**Short answer: no, and the model is sitting almost exactly on the optimum.
But you were half right for a reason worth fixing — the age slope is *flat*
when it should scale with how old the fighters are.**

Everything below is walk-forward out of sample: retrain each January on the
deployed 55-feature set and `report.json` hyper-parameters, predict the year
that follows, 4,804 fights over 2018–2026, every fight scored in both corner
orderings. Reproduced on two seeds; every number below matches to three
decimal places across them.

Run it with:

```bash
python3 pipeline/age_wf.py        # walk-forward preds, keeps the age columns
python3 pipeline/age_test.py      # A-E
python3 pipeline/age_test2.py     # F-I
python3 pipeline/age_sens2.py     # per-sd sensitivity
python3 pipeline/age_boost.py     # sweep + retrain intervention (~30 min)
```

The raw run log is not included in this repo.

---

## Why the intuition is reasonable

It is not a misreading of the model. `age_diff` really is the single most
influential column in it. Shifting one feature by ±1 standard deviation and
watching the mean prediction move:

| feature | swing per ±1 sd |
|---|---|
| **age_diff** | **−14.17 pts** |
| elo_diff | +8.51 |
| ctrl_vs_tddef | −7.39 |
| listed_lbs_diff | +6.82 |
| n_fights_diff | +6.40 |
| avg_opp_elo_diff | +5.63 |

Age moves the model two-thirds again as far as the Elo gap does, and it is
first of 55. Drop the two age columns and retrain and the walk-forward loses
**+0.0086 log loss** — more than any other family in the model. If you have
been sliding the age control and watching the number lurch, that is real.

Two things put it in proportion:

**Skill is spread over six columns and age over one.** Moving whole families
together by ±1 sd:

| family | cols | swing per ±1 sd |
|---|---|---|
| elo | 4 | **+19.53 pts** |
| age | 1 | −14.17 |
| size | 3 | +10.50 |
| record | 4 | +7.31 |
| striking | 4 | +4.22 |
| durability | 2 | −2.96 |

Skill still outranks age; it just does not do it through any single lever.
`age_max` ranks 43rd of 55, so essentially all of it is `age_diff`.

**Elo saturates and age does not.** Sweeping `elo_diff` alone, everything past
±75 is flat — the trees have no splits out there, because `elo_diff` has an sd
of only 47. Age keeps moving out to ±12 years. Compare them over their raw
ranges and age looks dominant; compare them per standard deviation and the gap
narrows to 14 vs 9.

---

## But the weight itself is right

Five independent checks, all pointing the same way — and it is the *opposite*
direction to over-weighting.

### A. The residuals slope the wrong way for the theory

`corr(age gap, residual) = −0.033`. Negative means the model is too **low** on
the younger fighter, not too high. In the tail:

| age gap | fights | model said | actually won |
|---|---|---|---|
| younger by 8+ | 318 | 64.6% | **68.2%** |
| younger by 5–8 | 519 | 60.6% | **63.6%** |
| younger by 3–5 | 514 | 56.7% | 55.4% |
| younger by 0–1.5 | 556 | 50.7% | 53.5% |

### B. The best correction adds age weight, it does not remove it

Fitting `logit(p) + k · age_diff` leave-one-year-out:

```
pooled k = −0.0731 per sd (5.27 yr)   95% CI [−0.1346, −0.0138]   P(k>0) = 0.011
leave-one-year-out log loss  0.64535 → 0.64515  (−0.00020)
by year: 2018 −0.067  2019 −0.096  2020 −0.056  2021 −0.091  2022 −0.065
         2023 −0.055  2024 −0.083  2025 −0.083  2026 −0.062
```

k is negative in all nine years and the interval excludes zero. Negative k
means *more* age loading. For the claim to hold, this number would have to be
positive.

### C. The retrain settles it

`feature_weights` biases XGBoost's column sampling toward or away from the age
features; `drop` removes them. Full walk-forward, two seeds each:

| age influence | mean log loss | vs deployed |
|---|---|---|
| ×0.1 | 0.64687 | **+0.00172** |
| ×0.25 | 0.64581 | **+0.00066** |
| **×1.0 (deployed)** | **0.64515** | **—** |
| ×4.0 | 0.64551 | +0.00036 |
| dropped | 0.65370 | +0.00855 |

Seed-to-seed spread is ~0.0001, so these are real differences. The deployed
setting is the minimum of the curve. Turning age down costs accuracy
monotonically; turning it up costs a little too. There is no version of "less
age" that is better.

### D. The market uses age *less*, and is worse at it

On the 3,646 fights with a closing price, partial regression of each side's
log-odds on the age gap, controlling for Elo, weight, reach, height and
experience:

| | log-odds per year of age gap |
|---|---|
| the results | −0.0650 |
| **sbet** | **−0.0569** |
| the market | −0.0414 |

The model is closer to what the outcomes support than the price is. This is
one of the few places sbet has an edge on the market rather than a deficit —
worth knowing before trading any of it away.

---

## Where you *are* right: the slope is flat and it should not be

> **Qualified by the full audit — see `FEATURE_AUDIT.md`.** The interaction's
> true bootstrap p is **0.0065** on 20,000 draws; the 0.0017 below was pinned
> at the floor of a 600-draw bootstrap, which is a censored p-value reported as
> a p-value. Scanning all 2,530 feature-moderator pairs in the model puts this
> one 18th, and nothing in that scan survives multiple-testing correction. As a
> pre-specified hypothesis it stands; as a discovery it would not.


Refitting k separately by `age_max` (the older fighter's age) is the one cut
where the picture changes sign:

| older fighter is | fights | k per sd | 95% CI | P(k>0) |
|---|---|---|---|---|
| under 30 | 1,039 | **+0.038** | [−0.087, +0.144] | 0.69 |
| 30–33 | 1,446 | −0.029 | [−0.137, +0.081] | 0.29 |
| 33–36 | 1,339 | −0.112 | [−0.229, −0.008] | 0.02 |
| 36+ | 980 | −0.134 | [−0.288, −0.001] | 0.03 |

A clean monotone gradient. In veteran matchups the model is significantly
under-weighting age. In young matchups k turns positive — which is exactly the
over-weighting you suspected — though on its own that band is not significant
(the interval covers zero comfortably).

The gradient itself is, and it is what pays out of sample. Fitting the
correction as a pure interaction with `age_max` beats the flat one by three
times:

```
flat slope only        k = −0.0731            LOYO Δlogloss  −0.00020
slope + interaction    k = −0.0388, −0.0534   LOYO Δlogloss  −0.00015
interaction only       k = −0.0706            LOYO Δlogloss  −0.00058
```

In plain terms, what that correction wants (positive = the model is currently
too high on the younger man):

| older fighter is | correction | on a 50/50 fight, per 5.3 yr of gap |
|---|---|---|
| 26 | +0.133 | **+3.3 pts** |
| 29 | +0.076 | +1.9 pts |
| 32 | +0.019 | +0.5 pts |
| 35 | −0.038 | −0.9 pts |
| 38 | −0.095 | −2.4 pts |
| 41 | −0.152 | −3.8 pts |

Five years between a 24 and a 29 year old is not five years between a 33 and a
38 year old, and the model currently prices them the same. It is over-weighted
in the first case and under-weighted in the second, and the two cancel so
neatly that every average-based check reports the loading as correct.

`age_max` is already a feature, so the model *could* learn this — it has the
raw material and does not use it. Two candidates, if you want to chase it:

1. An explicit `age_diff × age_max` interaction column, forced in the way
   `extra_rounds` is forced in the method model. The effect is arithmetic
   about ageing curves, not a hypothesis 900 validation fights should have to
   re-derive.
2. Replace the linear age gap with a decline-curve difference — something like
   `f(age_a) − f(age_b)` where f is flat to about 30 and falls after — which
   gets the same shape without spending a column on an interaction.

Both are worth about 0.0006 log loss on the evidence here, which is small but
larger than seed noise and consistent across both seeds and all nine years.

---

## Verdict

| claim | verdict |
|---|---|
| age_diff is the model's single biggest lever | **true** — 1st of 55, ahead of elo_diff |
| the Elo family still outweighs it | true — 19.5 vs 14.2 pts per sd |
| the age weight is too high overall | **false** — down-weighting costs accuracy monotonically; the deployed setting is the optimum |
| the model over-rates youth | **false on average** — it under-rates it, by ~3 pts in the 8+ year tail |
| the age weight is too high *somewhere* | **plausibly true** — in matchups where both fighters are under 30, worth about 3 pts |
| the age slope should not be flat | **true, but weaker than first reported** — p = 0.0065 as a pre-specified test, 18th of 2,530 scanned pairs, does not survive correction as a discovery. See `FEATURE_AUDIT.md`. |

Nothing here changes the deployed model. Per the brief, this is a measurement,
not a patch.
