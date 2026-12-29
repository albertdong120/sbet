# Methodology, experiments, and what didn't work

Written after the fact. Every number is measured.

---

## 0. The bottom line

**The model loses to the betting market, and every betting strategy built on it
loses money.** Measured over 4,936 fights with real odds:

- always pick the favourite: **66.0%**
- the market: **66.0%** accuracy, 0.6090 log loss, 0.7273 AUC
- this model: **62.8%** accuracy, 0.6442 log loss, 0.6745 AUC

Flat betting its positive-EV picks returns **−5.44%** (95% CI −9.3% to −1.6%),
which is *worse* than blindly backing favourites (−3.57%, i.e. roughly the vig).

That is not a defect in the build. It is what an efficient market looks like
from the outside, and it is the single most useful thing this project
established.

**Where the model does win: calibration.** ECE 0.0077 versus the market's
0.0176. It is more honest about its confidence than the market is. It is just
much less informed.

## 1. The diagnosis: sharpness, not weighting

| model confidence | share of fights | accuracy |
|---|---|---|
| 50–55% | 25.9% | 53.1% |
| 55–60% | 23.6% | 56.7% |
| 60–65% | 18.6% | 62.9% |
| 65–70% | 13.0% | 66.8% |
| 70–80% | 14.2% | **75.2%** |
| 80%+ | 4.7% | **77.8%** |

When it commits it is excellent. It commits on 19% of fights; a real market
prices 35–45% past 70/30. **Half of every card is a near coin flip to this
model**, and on those it goes 54.7%.

The gap to 66% is an information gap, not a fitting gap. No amount of
reweighting closes it — the market knows about injuries, camp changes and late
money, and none of that is in any public box score.

## 2. Data

**11,441 bouts**, 1993–2026: UFC, PRIDE (567), Strikeforce (605), WEC (362),
Invicta, TUF. Keyed on **stable fighter ids**, which matters more than it
sounds: there are eight name collisions in the roster, including two active
Bruno Silvas (185 lb and 125 lb) and two Jean Silvas (160 and 145). Name-keyed
joins were silently merging their careers and corrupting every rolling stat for
all four.

**Odds**: 6,924 fights, 2010–2026, from a public GitHub mirror. Used *only* as a
scoreboard. Nothing from that file except the moneylines reaches the model — it
also carries `R_avg_SIG_STR_landed`-style career averages that include the fight
in their own row, which is the classic leak.

## 3. The corner problem

The first-listed fighter wins **64%** of the time (57% recently). That is a fact
about how the UFC bills cards, not about fighting. Four defences, together:

1. every feature is a difference, so no column encodes which corner you are
2. every fight trains twice, as (A,B) and (B,A) with the label flipped
3. predictions are symmetrised: `p = (p(A,B) + 1 − p(B,A)) / 2`
4. **the Platt calibrator is fitted without an intercept** — corner assignment
   is arbitrary, so the calibration map must satisfy `f(−x) = 1 − f(x)`, which
   for a logistic link requires a zero intercept. Fitted normally it bakes in
   the corner base rate and the two probabilities sum to **1.078**.

Consequence: metrics are computed on the *mirrored* set, where the base rate is
exactly 50%. A symmetric model cannot and should not exploit billing order.

## 4. What earns its place

Group ablation — delete a family, retrain, measure the damage:

| group | damage |
|---|---|
| physical (age dominates) | 0.01115 |
| record | 0.00453 |
| **weight** | **0.00418** |
| elo | 0.00356 |
| durability | 0.00299 |
| striking | 0.00255 |
| grappling | 0.00250 |
| context | 0.00171 |
| opponent-adjusted | 0.00114 |
| KO recovery | 0.00112 |
| bonuses | 0.00041 |
| **rounds / cardio** | **0.00000** |

Top individual features: `age_diff` (by ~5x), `rel_off_vs_rel_def`,
`td_per15_diff`, `elo_diff`, `frame_r_z_diff`, `kd_taken_per15_diff`,
`td_def_diff`, `avg_opp_elo_diff`, `listed_lbs_diff`.

## 5. Experiments that did NOT work

Recorded because negative results are the expensive ones to rediscover.

### Grappling is not under-weighted

The hypothesis was that wrestling was being undervalued. The data says the
opposite — accuracy is *highest* on grappling-dominant matchups:

| segment | accuracy, low → high |
|---|---|
| takedown-rate gap | 61.7% → **66.2%** |
| ground-control gap | 61.3% → **66.1%** |
| takedown-defense gap | 59.6% → **66.1%** |

Every segment showed the same ~+0.04 bias, which is the corner base rate, not a
grappling failure. Grappling ranks low in ablation because it is *redundant*
with the striking and rating features, not because it is ignored.

### Cardio has no pre-fight signal

Round-count and cardio features were built explicitly — `cardio_ratio`,
`cardio_x_rounds`, `latefinish_x_rounds`, `gastank_x_rounds`, `is_five_round`.
**Not one survived feature selection**; permutation importance was 0.000 or
negative for all of them.

Two independent checks confirm it:

1. Within-fight R1→R2 output retention correlates with winning *that fight* at
   only **r = 0.094** — and that is a massive upper bound, since throwing more
   in round 2 is partly a *consequence* of already winning.
2. `cardio_ratio` is 38% missing and survivorship-biased: a fighter who gasses
   and gets finished in round 3 never produces a round-3 measurement.

5-round fights *are* more predictable (64.3% vs 61.6%), but that is a selection
effect — main events feature established fighters with more history — not a
cardio effect.

**Structural note:** a purely symmetric feature like `sched_rounds` carries no
standalone signal in a symmetric model, by construction. Splitting on it moves
both mirrored copies the same way, which contradicts their opposite labels. It
can only matter through interaction with an antisymmetric feature — and the
interactions were built, and the base cardio term is noise.

### Elo inactivity decay: the evaluations disagreed

| | single validation split | walk-forward |
|---|---|---|
| no decay | **0.6383** | 0.6512, ECE 0.0234, 4/10 buckets off |
| 1.5 pts/month | 0.6435 | **0.6503**, ECE **0.0070**, 0/10 off |

The walk-forward wins that argument — nine years of out-of-sample predictions
against one 769-fight slice. Decay stays. `pipeline/decay_test.py` reruns it.

### No segment has a betting edge

~25 segments were tested for positive ROI. The best-looking was 5-round fights
at +10.7%, which survives a chronological split — but its bootstrap 95% CI is
**[−4.1%, +26.1%]** with P(ROI ≤ 0) = 0.079, on 321 bets. With 25 segments
tested you expect one or two to look this good by chance, and "title fights"
*are* the 5-rounders, so those two apparent findings are the same fights counted
twice. **This is not evidence of an edge.** Worth tracking prospectively, worth
nothing retrospectively.

## 6. Three bugs, each invisible in the metrics

1. **A symmetric feature being negated.** `grappler_vs_striker` is a product of
   two antisymmetric terms, so it is unchanged under corner swap. Negating it
   fed the model contradictory values and a back-door corner signal.
2. **Elo never reached inference.** The exported state carried every rolling
   stat but not the Elo ratings, so `elo_diff` was silently NaN on every live
   prediction while backtests looked perfect. Fixed structurally: training and
   inference now share one row builder.
3. **`float(x or 0.0)` does not guard against NaN**, because NaN is truthy. One
   missing control-time cell poisoned a running league average permanently and
   made *every* control feature 100% NaN. Bit this pipeline twice.

## 7. Training

Chronological splits, never random k-fold. Objective is log loss, not accuracy.
Ensemble is 70% XGBoost / 30% logistic regression, weight chosen on validation
— on this sample size the two are near-tied and averaging beats both. Platt
beats isotonic, which overfits ~900 validation rows.

Walk-forward backtest: retrain each January, score only what follows, both
corner orderings. 12,472 out-of-sample predictions. A single hold-out said
65.5%; the walk-forward says 62.7%. Believe the walk-forward.

## 8. The underdog / mispricing thesis, tested

The idea: the model may pick fewer winners but still make money, because
underdogs pay. Correct in principle -- backing every favourite wins 66% and
still loses 3.5%. So it was tested directly, several ways.

**By how badly the market appears to misprice a fighter** (odds ratio: market
payout over model-implied payout):

| mispricing | bets | win rate | ROI |
|---|---|---|---|
| 1.00–1.25x | 2,315 | 48.0% | −2.87% |
| 1.25–1.50x | 1,045 | 36.0% | −5.31% |
| 1.50–2.00x | 735 | 26.9% | −10.37% |
| 2.00–3.00x | 232 | 19.4% | −8.22% |
| **3x+ (the "+700 vs +200" case)** | 39 | **7.7%** | **−52.56%** |

**The bigger the apparent bargain, the worse it does.** In the exact scenario
the thesis describes, the model went 3-for-39.

**By expected value** -- the mathematically correct framing, since
`EV = p·payout − (1−p)` is positive exactly when the model's probability
exceeds the implied one -- every threshold loses, and higher EV thresholds lose
*more*.

**Why**: the model is systematically compressed toward 50%. Conditional on the
market pricing a fighter at +400, the model says 30% and the truth is 9.8%. Its
overall calibration is excellent (ECE 0.0118, all ten reliability buckets inside
their intervals) because that is measured on its *own* prediction scale. It is
calibrated marginally, not conditionally on price.

Temperature scaling was tested to see whether it was simply under-confident:
T = 1.00 is already the log-loss optimum. Sharpening makes it worse. This is an
information ceiling, not a calibration knob -- the model prices 3.7% of fights
past 80/20 where the market prices 8.8%.

**Does the model add anything to the market at all?** Blending in log-odds and
choosing the weight on early fights only, the out-of-sample improvement over the
market alone is **+0.00003 log loss** on 2,473 later fights. Technically
positive; effectively nothing.

**The one durable finding**: never bet dogs longer than +250. It replicates in
both chronological halves (−15.5% then −32.3%) and removes essentially all the
loss. It does not create an edge — it stops the bleeding.

## 9. What would actually move the number

In order of expected value:

1. **Closing lines**, not opening lines. Closing-line value is the real
   scoreboard and a far sharper test than the ROI table.
2. **Regional and amateur records.** Accuracy is worst (59.6%) where experience
   is evenly matched; true debutants are still near-blank slates.
3. **Injury and short-notice data.** Not in any public source. The KO-recovery
   features are the buildable half and they contribute a little (0.00112).
4. **Judge-level tendencies.** ~45% of fights go to a decision; only referee is
   in this data, not the judges.
5. Accept that ~63% is close to the ceiling for a public-data, odds-free model,
   and that the interesting question is calibration and disagreement, not
   accuracy.

---

## 10. The method-of-victory model

The winner model answers "who". This one answers "who, and how", as a single
six-class problem: `A by KO`, `A by submission`, `A by decision`, and B's
three. That is exactly the shape the prop market prices, so the output is
directly comparable to a price.

### Why six classes and not two models

Winner and method are not independent. A fighter who wins by knockout is
usually winning a different kind of fight from one who wins a decision, and the
same features drive both. Modelling `P(winner)` and `P(method)` separately and
multiplying would assert an independence that the data does not have. The joint
model gets to learn that a big striking edge shifts probability from
`b_dec` to `a_ko` specifically, not uniformly.

### Symmetry, with a twist

Mirroring a row flips the features *and permutes the label*: A-by-KO becomes
B-by-KO. So the swap is a label permutation `SWAP = [3,4,5,0,1,2]` applied on
top of the ordinary feature negation, and prediction averages the forward view
with the mirrored view permuted back:

```
p = (model(x) + model(mirror(x))[SWAP]) / 2
```

This makes the output exactly invariant to corner assignment, to float32
precision (5.96e-08, the limit of XGBoost's prediction dtype).

Calibration is a single temperature fitted on the validation window. Unlike the
winner model's Platt step this needs no symmetry surgery: temperature scaling
acts on all six classes at once, so it commutes with the label permutation.

### It works, on its own terms

Walk-forward, retrained each January, 6,221 fights:

| | multiclass log loss | top-1 accuracy |
|---|---|---|
| base rate | 1.70871 | 27.7% |
| **the model** | **1.63126** | **31.5%** |

Collapsed across corners it is well calibrated across the whole range:

| | q1 | q2 | q3 | q4 | q5 |
|---|---|---|---|---|---|
| KO/TKO predicted | 20.9% | 26.6% | 30.6% | 35.8% | 47.1% |
| KO/TKO happened | 19.8% | 26.4% | 31.8% | 39.5% | 47.8% |
| submission predicted | 10.7% | 14.7% | 18.1% | 21.5% | 27.1% |
| submission happened | 10.9% | 14.0% | 19.9% | 22.1% | 23.5% |
| decision predicted | 35.9% | 44.9% | 49.5% | 54.3% | 62.3% |
| decision happened | 34.3% | 45.0% | 50.0% | 51.9% | 63.0% |

The joint winner×method tails are a different story, and that is where the
betting evaluation lives.

### The winner probability is NOT taken from this model

Summing `a_ko + a_sub + a_dec` gives a win probability. It is worse: 62.1%
accuracy on the walk-forward against the winner model's 66%-class numbers. The
API therefore shows one win probability, from the winner model, and uses the
method model only for the breakdown. Two different win probabilities on one
screen would be worse than one.

## 11. The prop market: a false positive, and how it was caught

The first prop evaluation returned this:

| EV > | bets | ROI |
|---|---|---|
| 0.00 | 10,788 | −5.4% |
| 0.25 | 6,499 | +7.0% |
| 0.50 | 3,981 | +27.4% |
| 1.00 | 1,630 | **+86.3%** |

An 86% return on a market the model *loses* to on log loss is not a finding, it
is a symptom. Five checks, in order:

1. **Is the join wrong?** No. The moneyline implied by the prop prices
   correlates 0.978 with the actual moneyline on the same fights.
2. **Is it calibration?** Partly. In the bins it bets, the model says 18.9%
   where 11.4% happens — it is *overconfident on longshots*, which should lose
   money, not make it.
3. **Is it concentrated?** Badly. 25 of 3,981 bets produced 84% of the profit.
4. **Is it stable out of sample?** No. First half −20%, second half +61%.
   Eight of twelve years negative.
5. **Did the DATA change?** Yes. This was the answer:

| season | median margin | mean margin | share of fights priced under 100% |
|---|---|---|---|
| 2015–2024 | 20–24% | 20–24% | 0.0–0.9% |
| 2025 | 14.2% | **0.5%** | **34.4%** |
| 2026 | 13.6% | **−6.2%** | **45.1%** |

A book's six prices must sum to more than 100% — the excess is its margin, the
reason it exists. A third to a half of the 2025–26 fights sum to *less*: a
market handing out free money on every one of them. Those prices are not real,
and they are precisely the seasons carrying the profit (2025 +141.67%, 2026
+111.76%).

Excluding them by a hard filter — not a threshold that happens to drop them —
the picture inverts:

| EV > | bets | hit rate | model said | ROI |
|---|---|---|---|---|
| 0.00 | 9,085 | 11.8% | 18.6% | **−20.8%** |
| 0.25 | 5,313 | 10.3% | 18.9% | **−20.1%** |
| 0.50 | 3,035 | 9.9% | 19.6% | −11.1% |
| 1.00 | 1,015 | 8.7% | 20.6% | −2.9% |

Negative in every one of the ten usable seasons. The model's calibration in the
bets it selects is badly off in a consistent direction: it says 8.0% where 2.3%
happens, 12.5% where 5.9% happens, 33.7% where 22.6% happens. That is selection
bias — we pick precisely the outcomes where the model is highest relative to the
market, which is where its error is largest — and it is the same failure as the
moneyline underdog result in §8, in a market with a 20% margin instead of 3.5%.

**Verdict: ship the method model as a prediction feature, not a betting
signal.** `method_eval.py` prints both the contaminated and the clean number
side by side, permanently, so nobody re-discovers the +86% and believes it.

## 12. Four silent defects

None of these produced an error. Each was found by a check that did not exist
before.

### The symmetry registry drifted

Every feature must be one of three things when the corners swap: unchanged,
negated, or exchanged with a partner column. The classification was a
hand-maintained set, duplicated in `train.py` (for the training mirror) and
`infer.py` (for the serving swap). Both copies were missing the same three
antisymmetric columns:

| feature | importance rank | what it is |
|---|---|---|
| `experience_certainty` | 6 of 90 | `elo_a·log1p(n_a) − elo_b·log1p(n_b)` |
| `momentum_x_youth` | 47 | trend difference |
| `subs_vs_subdefence` | — | `sub_att_a·sub_loss_b − sub_att_b·sub_loss_a` |

All three are `f(A,B) − f(B,A)`, so they negate. Not negating them meant:

- **in training**, the mirrored copy of each fight kept the original value
  against the flipped label — the same number arguing for both fighters, which
  is not "a feature that does nothing", it is active noise against a feature
  that has signal;
- **at serving**, `swap_row` produced a row that was not the mirror of its
  input, so the symmetrisation averaged two things that were not each other's
  reflection. `P(A beats B) + P(B beats A)` came out at **1.0015**.

Worse, all three carried monotonic constraints, so the model was being told a
direction for a quantity whose sign was scrambled half the time.

The fix is structural: the classification now lives once in `featurize.py`,
beside the code that creates the columns, and `symcheck.py` builds real rows
both ways on 120 random matchups and checks what the code *actually does*
against what the registry *claims*. It runs as a gate in `refresh.py`, before
training, because a stale registry gets baked into the model — fixing it at
serving time alone would make things worse, not better.

Measured over five seeds, the fix is worth about −0.001 log loss: inside the
noise. That is the point. The metrics could not see it.

### `momentum_x_youth` was `elo_trend_diff` wearing a hat

```python
row["momentum_x_youth"] = _sub(
    _mul(_sub(ea["elo"], ea["elo_3ago"]), -1.0 if False else 1.0),
    _mul(_sub(eb["elo"], eb["elo_3ago"]), 1.0))
```

`-1.0 if False else 1.0` is `1.0`. The youth term was never applied, so the
column was bit-for-bit identical to `elo_trend_diff` — maximum absolute
difference across 8,497 fights: exactly 0.0. A duplicate column dressed as an
interaction, and one the redundancy audit had missed because it only flagged
pairs above a correlation threshold *within* the selected set.

It now applies a real weight: `clip((40 − age)/15, 0, 1)`, on the theory that an
improving 27-year-old is likelier to keep improving than an improving
34-year-old, who is usually near his ceiling. Correlation with `elo_trend_diff`
is now 0.91 rather than 1.0000.

### The walk-forward was scored in one corner ordering

The archive lists a "red" and "blue" corner and the red fighter wins 56.8% of
the time. The model is corner-blind by construction, so it averages ~50%.
Scoring one way charges the model for that 6.8-point gap:

| scoring | n | log loss | accuracy | **ECE** |
|---|---|---|---|---|
| one ordering | 6,236 | 0.6467 | 61.9% | **0.0436** |
| both orderings | 12,472 | 0.6467 | 61.9% | **0.0075** |

Identical predictions. Log loss and accuracy are unaffected (they are
permutation-invariant here); calibration is off by 6×, and the reliability
curve showed observed above predicted in all ten bins — the signature of a base
rate mismatch, not of a miscalibrated model. Both orderings is the honest
denominator: the product never asks "does the red corner win", it asks about
two named fighters in an order the user chose arbitrarily. `final.both_corners`
does it now, for the walk-forward, the hold-out, the reliability curve and the
market comparison.

### The no-regression guard shipped the regression

`refresh.py` read the walk-forward log loss, retrained, and compared. But the
retrain overwrote `report.json` — the very file it read the "after" number
from — and `export_model` had already replaced `xgb.json` and `linear.json`
before the comparison ran. On a regression it printed `REFUSING TO SHIP` and
exited non-zero over a model that was, in fact, already serving.

It now copies `api/models` to a temporary directory first and restores it on
regression, so the refusal means something.

## 13. Reports that described a different model

`api/reports/group_ablation.csv` was an ablation of 90 features sitting beside
a model that had 55, because the importance and ablation tables were produced
by hand at various times rather than by the pipeline. `reports.py` now rebuilds
them from the *deployed* artifacts and `refresh.py` calls it, alongside
`scoreboard.py` for the market tables — which were also hand-produced, and
which `final.py` was silently deleting on every run by dumping a fresh
`report.json` over the merged one.

The rebuilt ablation on the 55-feature model:

| dropped | n | damage |
|---|---|---|
| physical | 49 | **+0.01437** |
| elo | 48 | **+0.01222** |
| opponent-adjusted | 52 | +0.00255 |
| record | 50 | +0.00253 |
| grappling | 49 | +0.00214 |
| weight | 48 | −0.00090 |
| context | 52 | −0.00099 |
| striking | 48 | −0.00174 |
| durability | 47 | −0.00194 |
| bonuses | 53 | −0.00329 |

Two groups matter; everything else is covered for by what remains. Note that
`est_fight_night_lbs_diff` is simultaneously the **4th most important single
feature** by permutation importance and a member of a group whose removal costs
nothing. Both are true: permutation importance asks "what if this one column
were noise, holding the rest fixed", ablation asks "what if this whole family
were gone". A feature that is individually informative and collectively
redundant scores high on the first and zero on the second. Reporting only one
of them is how the weight group looked worthless in the first place.

---

## 14. Distance: what five rounds actually changes

The bout-setup panel had three controls that did nothing — title fight, venue,
and round count. Two of them deserved to do nothing. The third did not.

### The winner probability: correctly unmoved

The intuitive story is that more rounds favours the better fighter — more time
to assert, less chance a fluke ends it. Tested on the walk-forward by fitting a
calibration slope separately for each distance (a logistic regression of the
outcome on the model's logit, no intercept, on the mirrored set; slope above 1
means the model is under-confident and real edges are larger than it says):

| | n | slope | 90% bootstrap interval | accuracy | mean model edge |
|---|---|---|---|---|---|
| 3 rounds | 5,683 | 1.054 | 0.972 – 1.141 | 61.8% | 0.113 |
| 5 rounds | 553 | **0.895** | 0.674 – 1.096 | 63.1% | 0.135 |

The five-round point estimate is *below* one — the opposite direction to the
theory — with an interval that comfortably covers it. Five-rounders do score
higher raw accuracy, but that is selection: their average model edge is 20%
larger, because main events are matchups the model already has a strong opinion
about. Conditional on the edge, distance adds nothing.

So the winner model ignoring `sched_rounds` is a measurement, not a gap.

### The method: a ten-point shift

| | n | decision | KO/TKO | submission |
|---|---|---|---|---|
| 3 rounds | 7,704 | 49.1% | 31.6% | 19.3% |
| 5 rounds | 726 | 40.2% | 43.1% | 16.7% |
| 5 rounds, title only | 322 | 44.4% | 37.6% | 18.0% |
| 5 rounds, non-title | 404 | **36.9%** | **47.5%** | 15.6% |

The non-title row is the control. Title fights are elite matchups where both
men are hard to finish, so if the whole effect were "five-rounders are special
fights" the non-title five-rounders would look like three-rounders. They look
*more* extreme instead. It is the extra ten minutes.

### Why the model could not see it

`sched_rounds` was in the feature table the whole time. It never survived
selection, and the reason is the shape of every other column.

This pipeline is built almost entirely from differences: `f(A) − f(B)`. That is
exactly right for "who wins" and exactly wrong for "does anyone get finished".
Two heavy-handed fighters with suspect chins produce a knockout regardless of
who lands first — and their difference in KO rate, and in KO-loss rate, is
zero. A model given only differences has no way to say "this is a firefight",
so it has nothing for `sched_rounds` to interact with, and a bare round count
on its own is a weak predictor.

v2.5 adds the missing shape:

- **twenty `_sum` columns** — `ko_rate_sum`, `ko_loss_rate_sum`,
  `late_finish_rate_sum`, `cardio_ratio_sum`, `avg_fight_mins_sum` and so on:
  the pairing's total, not the gap;
- **`ko_pressure`** = `ko_rate_A · ko_loss_rate_B + ko_rate_B · ko_loss_rate_A`
  — each man's power against the other's chin, added. The antisymmetric version
  of this (`power_vs_chin`) already existed and answers a different question:
  who finishes whom, rather than whether anyone does;
- **`sub_pressure`**, the submission analogue;
- **`extra_rounds`** (0 for three rounds, 1 for five), `max_minutes`, and the
  interactions of the pressure and finish terms with distance.

The method model then selects from the winner model's 55 features plus this
pool. It kept 61 features, 22 of them method-specific. Log loss went from
1.63126 to 1.60979 on the walk-forward, and validation from 1.593 to 1.576.

The same pool was offered to the winner model and made it slightly worse
(validation 0.62854 → 0.63043, test 0.61949 → 0.62102 over five seeds), which
is the expected result: "both men hit hard" says nothing about which one wins.
It was not adopted there.

### The interaction-without-a-main-effect trap

The first run of the new selection kept exactly one distance column:
`ko_pressure_x_rounds`. Validation liked it. It was nearly useless.

An interaction with no main effect can only express distance where the *other*
factor is non-zero. Sean O'Malley vs Merab Dvalishvili came back with
byte-identical probabilities at three and five rounds — 0.158 KO, 0.198
submission, 0.644 decision, both times — because Dvalishvili has never been
knocked out in the UFC, so his KO-loss rate is 0, so `ko_pressure` is ~0.004,
so `0.004 × rounds` is indistinguishable from `0.004 × 0` to a tree. A whole
class of matchups — anyone durable — was invisible to the control.

That ten extra minutes produce more finishes is not a hypothesis 902 validation
fights need to re-derive; it is arithmetic about how long the fight is. So
`extra_rounds` is now **pinned**: forced into the feature set regardless of
where permutation importance ranks it, the same way monotone constraints pin
directions we are already sure of, and only the interactions have to earn their
place. The final model carries five distance-bearing columns —
`extra_rounds`, `sched_rounds`, `ko_pressure_x_rounds`, `cardio_x_rounds`,
`cardio_sum_x_rounds`.

Pinning costs about 0.004 validation log loss. It buys a distance effect that
is present for every matchup rather than most of them, which is the difference
between a working control and a mostly-working one.

### Did it work?

Out of sample, the model's distance effect now matches the real one:

| | n | predicted KO | actual KO | predicted SUB | actual SUB | predicted DEC | actual DEC |
|---|---|---|---|---|---|---|---|
| 3 rounds | 5,669 | 31.95% | 32.07% | 18.36% | 18.33% | 49.69% | 49.60% |
| 5 rounds | 552 | 41.84% | 43.30% | 14.76% | 15.58% | 43.40% | 41.12% |

And it moves sensibly per matchup — bigger for strikers, smaller for
grapplers, never zero:

| matchup | Δ finish probability, 3 → 5 rounds |
|---|---|
| Pereira vs Ankalaev | +16.0 pts |
| Oliveira vs Topuria | +10.9 pts |
| Jones vs Aspinall | +6.9 pts |
| Makhachev vs Volkanovski | +6.7 pts |
| Zhang vs Shevchenko | +5.1 pts |
| O'Malley vs Dvalishvili | +4.0 pts |

## 15. Two controls removed

Kept only because nobody checked whether they did anything. Neither survived
feature selection in either model, at any point.

**Title fight.** Its real content is "five rounds, between elite opposition",
and both halves are already carried — by the round count and by Elo. It added
nothing on top. Note the distinction: `is_title` as a *bout setting* is gone;
`title_bouts_diff`, a fighter's own history of championship experience, remains
a candidate feature, because that is a fact about the fighter rather than a
switch on the panel.

**Venue altitude.** The lookup recognised ten cities. Across the entire
walk-forward that came to 189 fights — not enough to estimate anything, let
alone an interaction with cardio, which is what `cardio_x_altitude` was
attempting. Both columns are gone.

The API's `Context` model no longer declares either field. Pydantic ignores
unknown fields by default, so a client that still sends `is_title` or
`altitude_m` keeps working and the values are discarded — the front end can
drop the controls whenever it likes rather than in lockstep with the backend.

The general rule this leaves behind: a control that the deployed feature list
does not contain is not a feature, it is a promise the model cannot keep. Check
`linear.json` and `method_meta.json` before adding one to the panel.

## 16. Is weight under-weighted? A six-way audit

The hypothesis: the model leans too hard on Elo and not hard enough on size,
so a high-Elo fighter who is much lighter gets priced too high. Six tests,
all on the same 4,804 walk-forward out-of-sample fights (2018-26), scored in
both corner orderings. Scripts: `pipeline/weight_test.py`,
`weight_test2.py`, `weight_test3.py`, `weight_boost.py`.

**A. The residuals do slope on weight, in the direction predicted.**
Bucketed by estimated cage weight, the model is short of the truth at the
heavy end and long at the light end, monotonically:

| est. cage-weight gap | model says | actually won | miss |
|---|---|---|---|
| +8 lb or more | 56.4% | 62.4% | +6.0 pts |
| +5 to +8 | 54.7% | 58.4% | +3.7 |
| +3 to +5 | 52.9% | 55.4% | +2.5 |
| -3 to -5 | 47.1% | 44.6% | -2.5 |
| -8 or less | 43.6% | 37.6% | -6.0 |

**B. A fitted correction is positive and stable.** Adding `k` x (weight gap)
to the log-odds: `k = +0.085` per sd (3.5 lb) of estimated cage weight,
bootstrap CI over fights [+0.022, +0.150], P(k>0) = 0.99, and the year-by-year
fits are all positive and tightly clustered (+0.061 to +0.100). On listed
weight the same fit is weaker: k = +0.046, CI [-0.019, +0.105].

**C-F. Fights that really had a big gap.** Oriented toward the heavier man:

| listed gap | n | he won | model said | market said |
|---|---|---|---|---|
| >= 10 lb | 1,267 | 55.6% (+/-1.4) | 53.3% | 52.6% |
| >= 20 lb | 313 | 56.5% (+/-2.8) | 54.8% | 52.3% |
| >= 30 lb | 115 | 60.0% (+/-4.6) | 57.4% | 54.2% |
| >= 50 lb | 34 | 64.7% (+/-8.2) | 59.0% | 55.1% |

The stated scenario -- higher Elo but at least 15 lb lighter -- goes the same
way: with an Elo edge over 50, the model said 59.2% and the truth was 52.0%.
n = 37. Directionally right, statistically nothing.

**The model's response saturates.** Sweeping `listed_lbs_diff` across a real
test set with everything else held fixed: -50 lb gives 47.8%, -20 gives 48.1%,
+20 gives 57.0%, +50 gives 57.3%. Past about 20 lb the curve is flat -- a 50 lb
gap is priced exactly like a 20 lb one. `elo_diff` saturates the same way past
+/-120. So the intuition "a 50 lb gap should count for more than the model
gives it" is describing something the model genuinely does.

**G. Forcing more weight into the trees makes it worse.** `feature_weights`
biasing column sampling toward the seven weight features, walk-forward, 2 seeds
(seed noise 0.00014):

| boost | logloss | accuracy | says on heavier man in >=20 lb fights |
|---|---|---|---|
| x1 | 0.64515 | 62.41% | 54.8% |
| x5 | 0.64572 | 62.19% | 55.1% |
| x20 | 0.64564 | 62.38% | 55.1% |

A twentyfold boost moves the prediction on big-gap fights by 0.3 points, and
costs about 4x seed noise in log loss. The trees are not ignoring weight out of
neglect; there is no more signal in those columns for them to take.

**The market under-uses weight MORE than the model does.** Same fitted
correction on the closing line, same fights: market k = +0.080 vs model
k = +0.053 on listed weight; beyond 30 lb, market +0.175 vs model +0.107.
Whatever this effect is, the model is already ahead of the market on it, and
correcting for it moved flat-bet ROI from -4.28% to -4.02% against a *zero-vig*
book -- i.e. nothing.

**What survives.** Only the estimated-cage-weight correction. Leave-one-year-out
it is worth -0.00055 log loss and +0.65 points of accuracy (191 picks change,
111 right vs 80 wrong, one-sided p = 0.015). But the log-loss gain's own
bootstrap CI is [-0.00186, +0.00047], and the accuracy gain is concentrated in
2018-19 and reverses in 2022-24. Treat it as a real direction with an
unmeasurably small payoff, not as a fix.

**Verdict.** The direction of the hypothesis is right and shows up in five
independent tests. The magnitude is roughly 2 points of win probability per
3.5 lb of estimated cage weight, it is worth under a thousandth of a nat, and
the market is wronger about it than the model is. Do not re-weight. The one
change with a defensible case is letting the response keep rising past 20 lb
instead of flattening -- and that is 34 fights of evidence.


## 20. Why cross-division hypotheticals are not forecasts

Reported from a user hypothetical: Ilia Topuria (featherweight) vs Sean
Strickland (middleweight), booked at 185, returns P(Topuria) = 0.713. That is
not a bad estimate; it is not an estimate at all. `pipeline/ood_check.py`
carries the full diagnosis and a guard. The short version:

**The sweep.** Holding both fighters fixed and moving only the division the
bout happens at:

    115 lbs  0.737      170 lbs  0.719
    125 lbs  0.727      185 lbs  0.713
    135 lbs  0.728      205 lbs  0.695
    145 lbs  0.696      265 lbs  0.687
    155 lbs  0.706

Five points of movement across 150 pounds, and not monotonic -- the model likes
Topuria's chances slightly BETTER at welterweight than in his own division. For
scale, `age_diff` alone contributes +0.42 of log-odds to this matchup.

**Cause 1: the training sample is matchmaker-curated.** Every fight in it is one
a matchmaker chose to make. 59.0% of rows have `listed_lbs_diff` exactly 0; only
3.1% exceed 40 lbs. `|div_move| >= 2` is 0.81% of fighter-instances and
`|div_move| >= 3` is 0.03% -- six instances in 17,757. The model has never
observed an unfair fight, so it cannot have learned what one looks like.

**Cause 2: trees do not extrapolate.** Beyond the largest split threshold ever
learned, a GBM is constant. `div_move_a = +3` is therefore scored identically to
`div_move_a = +1`, and moving up one division is genuinely fine -- fighters do it
and win. The model is not ignoring the jump, it is capping it at the largest
jump it has evidence for.

**Cause 3: `est_fight_night_lbs` is computed backwards for this case.** It is
derived from the DIVISION LIMIT and the fighter's frame, so a featherweight
booked at 185 is assumed to weigh in at 185 and rehydrate from there. In the
sweep above the estimate gets LESS negative from welterweight (-10.7) to
heavyweight (-8.3): the size disadvantage shrinks as the fight gets heavier.
This is a real bug and it is the one part of this that is fixable -- the
estimate should start from the fighter's own historical weight, with the
division limit only as a ceiling.

**Cause 4: Elo is division-blind.** A featherweight's rating is earned inside a
pool of featherweights. There is no shared opponent graph between 145 and 185,
so a 45-point Elo edge across three divisions is not the same quantity as a
45-point edge inside one. The model treats them identically.

**Why more data does not fix it.** Of 634 bouts with a 30+ lb gap, the heavier
fighter wins 57.7% at 30-50 lbs, 48.6% at 50-100 lbs, and 20.5% past 100 lbs.
That last figure is not physics -- it is 1993-95 novelty bouts where a trained
grappler beat an untrained giant. Adding the open-weight era to training would
teach the model that being much bigger is a DISADVANTAGE. The only data that
looks relevant is actively misleading.

**What was done.** No probability is corrected -- there is no evidence base to
correct toward, and inventing one would be worse than saying so. `ood_check.py`
classifies a matchup as `in_range` / `sparse` / `extrapolated` against measured
percentiles of the training distribution and returns the reasons, so the UI can
present the number with the honesty it deserves. Fixing `est_fight_night_lbs`
is tracked as a separate change; the other three causes are properties of the
data, not defects in the code, and the correct response to them is disclosure.
