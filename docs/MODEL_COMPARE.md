# Who wins vs how and when it ends

**In absolute terms the winner model is clearly better at its job. Measured
against the market that prices each question, it is clearly the worst of the
three — and the duration model is statistically indistinguishable from the
totals price.**

```bash
python3 pipeline/model_compare.py     # api/reports/model_compare.csv
```

## The scale

Comparing 0.6455 against 0.9837 against 0.6663 is meaningless — different class
counts, different base rates. The comparable quantity is the fraction of the
*available* uncertainty each model removes:

    skill = (H_base − H_model) / H_base

`H_base` is the best no-information forecast for that question: exactly `ln 2`
for who-wins, where 50/50 is forced by the model's corner symmetry rather than
estimated, and the empirical class prior for the rest. Skill is 0 for a model
that knows nothing and 1 for one that is never wrong, on any number of classes.

## Absolute skill

| question | n | classes | base ll | model ll | **skill** | 95% CI |
|---|---|---|---|---|---|---|
| **who wins** | 9,872 | 2 | 0.6931 | 0.6455 | **6.87%** | [6.04, 7.67] |
| how it ends (KO/SUB/DEC) | 6,221 | 3 | 1.0252 | 0.9837 | 4.04% | [3.31, 4.71] |
| goes the distance | 7,169 | 2 | 0.6930 | 0.6663 | 3.85% | [3.14, 4.53] |
| which round it ends in | 7,169 | 5 | 1.2403 | 1.2118 | 2.29% | [1.80, 2.73] |

Who-wins wins, and the intervals do not overlap (6.04 vs 4.71). Predicting the
winner extracts about **1.7×** as much of the available information as
predicting the method, and **3×** as much as naming the round.

That ordering is not a defect. Who wins is largely a question about the two
fighters, which is what the feature set is built from. How and when a fight
ends depends on styles interacting, referee discretion, a single landed shot —
much more of it is irreducible.

## Skill relative to the market pricing the same question

| question | model | market | **share** | 95% CI |
|---|---|---|---|---|
| **who wins** | 6.87% | 12.15% | **56.5%** | [51.1, 61.8] |
| how it ends, vs prop market | 3.92% | 6.05% | 64.7% | [54.1, 76.6] |
| goes the distance, vs totals market | 3.52% | 4.13% | **85.2%** | [65.0, 111.9] |

*Share* is how much of the market's own edge over the baseline the model
reproduces; 100% would mean matching the price. The ordering **reverses**, and
the who-wins and goes-the-distance intervals do not overlap.

So the model is *absolutely* best at who wins and *relatively* worst at it.
That is exactly what you would expect: the moneyline is where the money and the
information go — injuries, camps, late steam — so the price there is very hard
to match. Nobody is working as hard on round totals.

Prop-market rows exclude 2025–26, whose prop prices the README documents as
corrupted (34–45% of fights priced under 100%).

## Head to head, identical fights, identical target

`y_dist` in the duration model is exactly `went_distance`, and the method
model's DEC class is the same event — so the two models can be scored against
each other directly. n = 4,688, base rate 0.4953:

| | log loss | skill | share of market edge | P(beats market) |
|---|---|---|---|---|
| method model's P(dec) | 0.67025 | 3.30% | 82.6% | 0.101 |
| **duration model** | 0.66658 | **3.83%** | **95.9%** | **0.390** |
| average of the two | 0.66613 | 3.89% | 97.5% | 0.440 |
| totals market | 0.66544 | 3.99% | — | — |

Two things worth keeping:

1. **The dedicated duration model beats the method model at its own DEC class**
   (3.83% vs 3.30%) — the specialist earns its place.
2. **On this question the model is not beaten by the market.** P(beats
   market) = 0.39 for the duration model and 0.44 for the average, against
   **0.000** for the winner model on the moneyline. The gap that is decisive on
   who-wins simply is not there on goes-the-distance.

Averaging the two models is nominally best but only −0.0004 log loss over the
duration model alone, well inside noise — a hint, not a finding.

## The answer, in one line

Better at who wins — by about 1.7× on the information it extracts. But the
moneyline is the one question where the market comprehensively beats it, and
"does this go the distance" is the one question where it does not.

**None of this makes the totals a bet.** A model level with the price still
loses the vig, which is the same argument the README makes about the moneyline.
The duration model has never been evaluated for ROI against real totals prices;
that would be the next measurement, and the prior from every other market in
this repo is that it does not clear the margin.
