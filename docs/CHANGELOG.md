# Findings and version history

The detailed results behind the short version in the [README](../README.md),
and what changed in each release. [SPEC.md](SPEC.md) has the full methodology.

## Against the betting market

**The model does not beat the betting market, and it does not make money.**

That is measured, not assumed, over 4,936 fights with real prices, every
prediction fully out of sample:

| | accuracy | log loss | Brier | AUC | calibration |
|---|---|---|---|---|---|
| **Always pick the favourite** | **66.0%** | — | — | — | — |
| **The market** (de-vigged) | 66.0% | **0.6090** | **0.2109** | **0.7273** | 0.0176 |
| **sbet v2.6** (never sees odds) | 61.9% | 0.6468 | 0.2279 | 0.6689 | **0.0132** |

Flat-betting the model's positive-expected-value picks, at the market's own
price, walk-forward:

| strategy | bets | ROI | P(truly negative) |
|---|---|---|---|
| everything the model likes | 4,363 | **−5.25%** | 1.00 |
| **+EV dogs longer than +250** | 980 | **−22.22%** | 1.00 |
| +EV, price −350 to +250 | 3,327 | −0.33% | 0.58 |
| +EV, price −350 to +250, ¼ Kelly | 3,327 | +0.62% | 0.40 |
| always back the favourite | 5,022 | −3.24% | 1.00 |

**All of the loss is concentrated in long-odds underdogs.** The model cannot
tell a genuine 10% underdog from a 30% one:

| market price | bets | model says | market says | actually won | error |
|---|---|---|---|---|---|
| −300 or shorter | 1,281 | 65.6% | 78.4% | 82.6% | −17.0 pts |
| −300 to −150 | 2,427 | 57.2% | 64.2% | 63.8% | −6.5 pts |
| −150 to +150 | 3,262 | 48.8% | 47.7% | 48.2% | +0.6 pts |
| +150 to +250 | 1,746 | 41.3% | 33.0% | 32.3% | +9.0 pts |
| +250 to +400 | 778 | 35.9% | 23.6% | 20.3% | +15.6 pts |
| **+400 or longer** | 378 | **30.5%** | 15.5% | **9.8%** | **+20.7 pts** |

Restrict to prices between −350 and +250 and the loss nearly disappears; add
quarter-Kelly staking and it comes out marginally positive. But that interval
still spans zero, and the cutoff was chosen after seeing the data. Track it
prospectively; do not bet it.

Note what the second row of the first table implies: the market's own margin is
about 3.5%, so a model that merely **matched** the market would still lose 3.5%.
Being roughly as good as the price is not a strategy.

The one thing the model wins on is **calibration**: when it says 65%, 65% is
what happens. It is simply less *informed* — the market knows about injuries,
camps and late money, and it prices 35–45% of fights past 70/30 where this
model manages 19%.

Use it as an independent second opinion. Do not use it as a betting signal.

## How a fight ends

v2.4 added a second model over the same features: a six-class head predicting
**A by KO / A by submission / A by decision** and B's three. v2.5 taught it
about **distance**, which is the one thing on the bout-setup panel that
genuinely changes the answer.

Championship distance does not change *who* wins. It changes *how*:

| | decision | KO/TKO | submission |
|---|---|---|---|
| 3 rounds (n=7,704) | 49.1% | 31.6% | 19.3% |
| 5 rounds (n=726) | 40.2% | 43.1% | 16.7% |
| 5 rounds, non-title (n=404) | **36.9%** | **47.5%** | 15.6% |

Ten extra minutes is two more rounds of accumulated damage against a tiring
opponent, and that is where late stoppages come from. The non-title row matters
because it strips out the "elite, evenly matched" confound — the effect gets
*stronger*, so it is distance doing the work, not the calibre of the fight.

The model now reproduces that, out of sample:

| | n | predicted KO | actual KO | predicted DEC | actual DEC |
|---|---|---|---|---|---|
| 3 rounds | 5,862 | 31.9% | 32.5% | 49.6% | 49.4% |
| 5 rounds | 575 | 42.0% | 43.7% | 43.0% | 40.9% |

Concretely (v2.5 numbers), Pereira vs Ankalaev at light heavyweight went from **42% KO / 49%
decision** over three rounds to **57% KO / 33% decision** over five. The win
probability stays at 0.4396 in both, which is correct — see below.

Collapsed across corners it is well calibrated across the whole range, on 6,437
walk-forward fights:

| KO/TKO predicted | 19.5% | 26.2% | 30.9% | 37.0% | 50.6% |
|---|---|---|---|---|---|
| **actually happened** | 18.2% | 25.4% | 33.2% | 40.7% | 49.8% |

It beats the base rate comfortably (multiclass log loss 1.612 against 1.709)
and gets the top outcome right 32.3% of the time against a 27.4% base rate.

**It is still not a bet.** The prop market scores 1.543 to the model's 1.615,
and flat-betting the model's edges lost money at every threshold tested (−1% to
−20%); at EV > 0.25 it lost in nine of the ten usable seasons.

> An earlier pass reported +86% ROI on props. It was a data artifact, and the
> story is worth keeping. The 2025–26 prop prices in the odds file are
> corrupted: 34% of 2025 fights and 45% of 2026 fights are priced at *under*
> 100% across the six outcomes, which is a book paying out more than it takes
> in on every one of them. Prior seasons run 20–24% margin with under 1% of
> fights below 100%. Those two seasons carried the entire profit, and 25 of
> 3,981 bets carried 84% of it. Excluded, the edge is gone. `method_eval.py`
> now excludes them by a hard filter and prints both numbers side by side.

## Why the win probability ignores the round count

Because it should. The intuition is that five rounds gives the better fighter
more time to assert, so the favourite should be safer. Measured on the
walk-forward, that is not what happens — fitting a calibration slope separately
by distance (slope above 1 means the model is under-confident, real edges
bigger than stated):

| | n | slope | 90% interval | accuracy |
|---|---|---|---|---|
| 3 rounds | 5,683 | 1.054 | 0.972 – 1.141 | 61.8% |
| 5 rounds | 553 | **0.895** | 0.674 – 1.096 | 63.1% |

The point estimate for five-rounders goes the *opposite* way to the theory, and
its interval covers 1 comfortably. Five-rounders do show higher raw accuracy —
63.1% vs 61.8% — but that is selection, not distance: their average model edge
is 0.135 against 0.113, because main events are matchups the model already has
strong opinions about.

So distance lives in the method model, where it is worth ten points of outcome
mix, and not in the winner model, where it is worth nothing. That is a
measurement, not an omission.

## Controls that were removed in v2.5

Two bout-setup options were deleted rather than left on screen implying they
did something:

- **Title fight.** Never survived feature selection in either model. Its real
  content — five rounds, elite opposition — is already carried by the round
  count and by Elo. Fighters' own `title_bouts` history remains a feature.
- **Venue / altitude.** The lookup matched ten cities, which came to 189 fights
  in the entire walk-forward. Nowhere near enough to learn from, and never
  selected.

The API still accepts both fields from an older client and ignores them, so
nothing breaks mid-edit.

## What the model is

Built from **11,661 bouts** through 2026-12-12 — UFC plus PRIDE, Strikeforce, WEC
and Invicta — from a ufcstats archive keyed on stable fighter ids. Every bout feeds
Elo and the fighter histories; the models are fitted on the 8,714 decided since 2010.

| | |
|---|---|
| Algorithm | XGBoost + logistic regression, blended, Platt-calibrated |
| Features | 55, selected on validation from 136 candidates |
| Roster | 1,278 fighters active in the last four years |
| Walk-forward | 61.8% accuracy, log loss 0.6487, AUC 0.6669, ECE 0.0158 |
| Calibration | 8 of 10 reliability buckets inside their 95% intervals (v2.5: 10 of 10) |
| Method model | 6-class, 51 features incl. distance, mlogloss 1.612 vs 1.709 |

Every number above is scored in **both corner orderings** — see below.

### Guarantees

- **Symmetry.** `P(A beats B) + P(B beats A) = 1` to floating-point epsilon,
  and `symcheck.py` proves it on every build.
- **No leakage.** Every feature is computed strictly from earlier fights.
- **Real SHAP.** XGBoost's built-in TreeSHAP, verified identical to the `shap`
  package, without depending on it.
- **One row builder.** Training and inference call the same function, so they
  cannot drift — the bug that once left `elo_diff` silently NaN in production.
- **One symmetry registry.** Which columns negate when the corners swap is
  declared once, next to the code that builds them, and machine-checked.

## What v2.6 changed

**The archive can grow again.** `refresh.py` downloaded a fresh ufcstats mirror
every run and nothing read it, so every fighter was frozen at 2026-08-08.
`topup.py` now merges the mirror into the archive: 17 events and 220 fights,
through UFC 335 (2026-12-12). `topup.py --check` replays the converter over the
8,855 fights both sources share; every round statistic agrees.

**The shipped models learn from every fight.** `final.py` and `method_final.py`
used to ship the validation-stage model, fitted on fights before July 2023, so
retraining could never teach them anything recent. They now refit the validated
recipe (same features, parameters, tree count and calibration) on all fights
since 2010. The refitted model has seen every fight and so cannot be scored;
the walk-forward scores the recipe.

**It is not a more accurate recipe.** On the 6,236 fights both versions scored,
walk-forward log loss went 0.6467 → 0.6481, inside the 0.005 guard but slightly
worse, and calibration slipped (ECE 0.0075 → 0.0158). What v2.6 buys is current
fighters, not a sharper model.

**Recency** lives in the fighter stats (900-day half-life) and in Elo. The models
weight every training fight equally; for the duration model, recency-weighting
the training fights was tried and scored worse.

**`refresh.py`** now retrains the duration model too, stops if a script fails,
hands the method model the new winner features instead of the previous run's, and
compares old against new on the same fights.

## What v2.5 changed

**The method model got its own feature set.** Almost every column in this
pipeline is `f(A) − f(B)`, which is the right shape for "who wins" and the
wrong shape for "how does it end": two heavy-handed fighters with poor chins
produce a knockout regardless of which one lands first, and their *difference*
is zero. v2.5 adds twenty symmetric `_sum` columns plus `ko_pressure` and
`sub_pressure` (each man's finishing against the other's vulnerability, added
rather than subtracted), and lets the method model select from that pool on its
own. Method log loss went 1.631 → 1.610; the winner model was offered the same
columns and got measurably worse with them, so it does not use them.

**The distance main effect is pinned, not selected.** The first run of the new
selection kept only `ko_pressure_x_rounds` — an interaction with no main effect
— and the result was a model blind to distance whenever the other factor was
near zero. O'Malley vs Dvalishvili returned byte-identical probabilities at
three and five rounds, because Dvalishvili has never been knocked out, so his
KO-pressure term is ~0 and 0 × rounds is 0 either way. That ten extra minutes
produce more finishes is arithmetic about fight length, not a hypothesis 902
validation fights need to re-derive, so `extra_rounds` is now forced in the
same way monotone constraints force directions we already know. It costs about
0.004 log loss and buys an effect that is present for every matchup.

## What v2.4 fixed

Four defects, none of which produced an error message.

**Three features were mirrored wrong.** `experience_certainty` (importance rank
6), `momentum_x_youth` and `subs_vs_subdefence` are all built as
`f(A,B) − f(B,A)`, so they negate when the corners swap. Both the training
mirror and the serving swap had a hand-maintained list of such columns, and
both lists were missing all three. In training that meant the mirrored copy of
every fight carried the *original* value against the *flipped* label — the same
number arguing for both fighters. At serving it broke the symmetrisation:
`P(A) + P(B)` came out at 1.0015. The classification now lives once in
`featurize.py`, and `symcheck.py` builds real rows both ways and fails the
build if the declaration does not match what the code does.

**`momentum_x_youth` was a duplicate.** It read
`_mul(trend_a, -1.0 if False else 1.0)` — the youth term was never applied, so
the column was bit-for-bit identical to `elo_trend_diff` (maximum difference
over 8,497 fights: exactly 0.0). It now applies the weight its name promises.

**The walk-forward was scored in one corner ordering.** The archive's
first-listed fighter wins 56.8% of the time; the model is corner-blind by
construction and averages ~50%. Scored one way that gap is reported as model
error — ECE 0.0436. Scored both ways, on identical predictions, 0.0075. The
second number is the honest one, because the product never asks "does the red
corner win", it asks about two named fighters in an arbitrary order.

**The no-regression guard did not guard anything.** `refresh.py` compared log
loss before and after — but read the "after" number from a `report.json` that
training had already overwritten, next to serving artifacts the exporters had
already replaced. It printed `REFUSING TO SHIP` over a model that had shipped.
It now copies `api/models` aside first and restores it on regression.

The mirror fix is a correctness fix, not an accuracy fix: measured over five
seeds it is worth about −0.001 log loss, which is inside the noise. It was
worth doing because a model that is wrong in a way the metrics cannot see is
the expensive kind of wrong.

## What v2 added over v1

| | v1 | v2 |
|---|---|---|
| accuracy (same window) | 61.9% | **63.0%** |
| log loss | 0.6503 | **0.6446** |
| AUC | 0.6656 | **0.6743** |

- opponent-adjusted stats (what you did vs what the opposition usually allows)
- recency weighting (~2.5-year half-life) and shrinkage toward league priors
- PRIDE / Strikeforce / WEC history, so fewer blank-slate fighters
- KO-recovery features — the buildable half of "returning from injury"
- fight-night weight: a 155 lb fighter rehydrates to 175–190 depending on
  frame, and the estimate is built from height, reach and density rather than
  BMI alone
- explicit weight-class-move interactions
- stable fighter ids, which fixed **two different active Bruno Silvas** (185 lb
  and 125 lb) whose careers were being merged into one

## What actually carries the model

Group ablation on the deployed 55 features — drop a whole family, see what
breaks:

| dropped | damage (log loss) |
|---|---|
| physical (age, height, reach, stance) | **+0.0129** |
| Elo (all three tables + strength of schedule) | **+0.0112** |
| record | +0.0063 |
| bonuses | +0.0039 |
| opponent-adjusted | +0.0036 |
| rounds/cardio, context, grappling, fight-shape, durability | +0.0008 to +0.0025 |
| weight, striking | < 0 |

Two groups matter most and much of the rest is redundancy — dropping it costs
little because Elo and age already carry the same information. Individually,
`est_fight_night_lbs_diff` is the 2nd most important single feature; it
just does not survive having the whole family removed at once, because the
others cover for it. Both numbers are true and they answer different questions.
