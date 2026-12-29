# Every feature, both models

**The winner model is clean — 2,631 tests, nothing survives correction. The
method model has a real weakness on the finish axis, but the correction for it
does not survive a prospective test (`METHOD_CORRECTION.md`). And the "drop the
useless features" instinct that this audit's own ablation table invites is
wrong, expensively so — there is a measurement below that shows how wrong.**

Three tests per feature, run on walk-forward out-of-sample predictions, then a
leave-one-feature-out retrain for all 116 features, then whatever the screen
flagged got chased down. Everything reproduced on a second seed.

```bash
python3 pipeline/audit_wf.py winner        # OOS preds carrying every column
python3 pipeline/audit_wf.py method
python3 pipeline/audit_screen.py           # winner: level + confidence
python3 pipeline/audit_interact.py         # winner: 2,530 moderated-level pairs
python3 pipeline/audit_calib.py            # is the closed-form p trustworthy?
python3 pipeline/audit_method_screen.py    # method: finish axis + winner axis
python3 pipeline/audit_method_verify.py    # calibration confounds
python3 pipeline/audit_method_joint.py     # how many independent findings?
python3 pipeline/audit_method_capacity.py  # mis-weighting or under-fitting?
python3 pipeline/audit_lofo.py winner      # leave-one-feature-out (slow)
python3 pipeline/audit_prune.py lofo && python3 pipeline/audit_prune.py evaluate
```

The raw run log is not included in this repo.

---

## What was tested, and why it is three tests and not one

The question is never "is this feature important". It is: **given what the
model already does, is there a correction on this feature that the results
support?** A feature can be enormously important and perfectly weighted, or
barely used and badly weighted.

| test | correction | asks |
|---|---|---|
| **level** | `logit(p) + k·z(x)` | is the loading wrong? |
| **confidence** | `logit(p)·(1 + g·s(x))` | is the model over/under-confident where this feature is high? |
| **moderated level** | `logit(p) + k₂·z(x)·s(m)` | is the loading wrong *somewhere* — flat where it should vary with `m`? |

The third exists because the age audit's finding was of exactly that shape, and
a screen of the first two would have returned "age is fine" with a straight
face.

One constraint drives the design. `P(A beats B) + P(B beats A) = 1` is
guaranteed and build-checked in this repo, so any correction added to the
winner log-odds must itself flip when the corners swap. That means a
**symmetric** column (`_sum`, `age_max`, `sched_rounds`, `div_ordinal`) can
carry no level correction at all — adding `k·age_max` to the log-odds would
break the guarantee. Symmetric features get the confidence test, where the
moderator is symmetric and `logit(p)` supplies the antisymmetry. Antisymmetric
features get both, and their moderator is `|x|`.

---

## Winner model: nothing is mis-weighted

**2,631 tests. Zero survive Benjamini-Hochberg at q = 0.10.**

| screen | tests | survive |
|---|---|---|
| level + confidence | 101 | 0 |
| moderated level (46 features × 55 moderators) | 2,530 | 0 |

And this is not a power problem. Under a global null of "nothing is
mis-weighted anywhere", a scan of 2,530 tests should throw small p-values at a
known rate. It throws **fewer**:

| | observed | expected under the null | ratio |
|---|---|---|---|
| p < 0.05 | 110 | 126.5 | 0.87 |
| p < 0.01 | 20 | 25.3 | 0.79 |
| p < 0.005 | 5 | 12.7 | 0.40 |
| p < 0.001 | **0** | **2.5** | **0.00** |

The smallest p-value in the entire 2,530-test scan is 0.0014, where the
smallest of 2,530 draws from the null lands near 0.0004. There is nothing
hiding under the correction; the scan is quieter than chance.

Before trusting that, the closed-form test was calibrated against a proper
bootstrap over fights on 35 pairs stratified across the whole p range:
**median `p_LR / p_boot` = 1.03, r = 0.99**. It is not conservative, and even
dividing every p-value by 4 leaves nothing surviving. Both screens reproduce on
seed 13 (0 of 101, same ordering).

### The correction to the age audit

The `age_diff × age_max` interaction I reported has a true bootstrap p of
**0.0065** on 20,000 draws. The 0.0017 in the earlier write-up was pinned at
the floor of a 600-draw bootstrap — a censored p-value reported as a p-value,
which I should have caught. And it ranks **18th of 2,530** pairs; seventeen
others beat it nominally and none survives correction.

It is not nothing: as a *pre-specified* hypothesis — ageing curves are a
physical prior, not something the scan suggested — p = 0.0065 stands, and the
`age_max` band gradient and its LOYO gain are still there. But as a
*discovery* it would not survive, and the honest reading is that it sits at the
edge of this model's noise floor rather than comfortably outside it. Chase it
if you believed the ageing-curve story before looking; do not chase it because
the number looked small.

---

## The ablation table, and the trap inside it

Leave-one-feature-out, full walk-forward retrain per feature:

**Winner model** (full model log loss 0.64535):

| feature | damage | | feature | damage |
|---|---|---|---|---|
| age_diff | **+0.00832** | | frame_index_sum | −0.00065 |
| elo_diff | +0.00181 | | late_finish_rate_diff | −0.00053 |
| avg_opp_elo_diff | +0.00111 | | str_def_diff | −0.00041 |
| ref_stoppage_rate | +0.00038 | | ko_loss_rate_diff | −0.00038 |
| win_pct_diff | +0.00036 | | damage_taken_diff | −0.00038 |

**28 of 55 features have negative damage** — the model scores better without
them. In the method model it is **52 of 61**, with damages up to −0.0021, far
above the ~0.0001 seed noise.

That table says *prune*. **Do not prune.** Selecting on the early walk-forward
years (≤2022) and evaluating on years the selection never saw (2023+), three
seeds each:

| feature set | n | early ll | **LATE ll** | vs deployed |
|---|---|---|---|---|
| **all 55 (deployed)** | 55 | 0.65858 | **0.62862** | — |
| drop damage < −0.0002 | 26 | 0.65905 | 0.63956 | **+0.01094** |
| drop damage < 0 | 12 | 0.66525 | 0.64047 | **+0.01185** |
| keep damage > +0.0001 | 7 | 0.66984 | 0.64289 | +0.01427 |
| keep top 10 | 10 | 0.66873 | 0.64374 | +0.01512 |
| keep top 3 | 3 | 0.67181 | 0.64499 | +0.01637 |

Every pruned set is worse by 0.011–0.016 log loss — an order of magnitude
larger than every other effect in this document. Leave-one-out measures the
marginal value of removing **one** feature while the other 54 stay to cover for
it. Removing 43 at once removes the coverage too. The negative damages are
evidence of redundancy, and in this model **redundancy is load-bearing** —
which is the same thing the README's group ablation says, stated per feature.

So the winner model's feature set is not bloated and its weights are not wrong.
On the evidence here it is at its optimum for this algorithm and this data.

---

## Method model: six real findings on the finish axis

The method model has two axes and a feature can be wrong on one and right on
the other:

- **finish axis** — KO vs SUB vs DEC, collapsed across corners. Corner-invariant,
  so the correction must be symmetric, and it is fitted unmirrored (mirroring
  here would halve every standard error for free). This is what the product
  actually surfaces: `infer.predict_method` returns `ko`/`sub`/`dec`/`finish`.
- **winner axis** — which corner wins, as this model sees it. Largely academic
  for the product, since the winner model supplies P(A).

**17 of 157 tests survive BH at q = 0.10** (18 on seed 13, same features).
The p-value distribution is nothing like the winner model's:

| axis | tests | p<0.05 (expect) | p<0.01 (expect) | min p (expect) |
|---|---|---|---|---|
| finish | 61 | **19** (3.1) | **11** (0.6) | 0.00001 (0.016) |
| winner | 96 | 14 (4.8) | 5 (1.0) | 0.000001 (0.010) |

### They are not calibration drift

The method model's tuned temperature swings 0.85–1.15 across the walk-forward,
so anything with a time trend — `is_womens` and `div_ordinal` both have one —
could be picking up calibration instability rather than a feature effect. Every
test was refitted with a global intercept and then with per-year intercepts in
the null. The p-values barely move:

| feature | p bare | p given global | p given year | LOYO Δll |
|---|---|---|---|---|
| is_womens | 0.000006 | 0.000007 | 0.000008 | −0.00152 |
| kd_per15_sum | 0.000022 | 0.000025 | 0.000023 | −0.00148 |
| avg_fight_mins_sum | 0.000085 | 0.000085 | 0.000068 | −0.00130 |
| layoff_days_diff | 0.001008 | 0.000992 | 0.000872 | −0.00082 |
| td_def_sum | 0.000802 | 0.000734 | 0.000569 | −0.00074 |
| div_ordinal | 0.001016 | 0.001023 | 0.000880 | −0.00066 |

Six of the 25 tested were calibration drift and dropped out. Seventeen survive
year effects *and* pay leave-one-year-out.

### Six of them are independent, worth 0.5%

Forward stepwise, scored leave-one-year-out at every step, against a
leave-one-year-out intercept so nothing gets credit for the recalibration it
rides in on:

| step | correction | cumulative LOYO gain |
|---|---|---|
| 1 | is_womens | −0.00152 |
| 2 | kd_per15_sum | −0.00234 |
| 3 | layoff_days_diff | −0.00315 |
| 4 | elo_grp_diff | −0.00378 |
| 5 | td_def_sum | −0.00443 |
| 6 | ko_pressure_x_rounds | −0.00483 |

**−0.00483 on a 3-class base of 0.98375 — 0.49% of the method model's log
loss, out of sample.** Seed 13 gives −0.00508 (0.52%) with five of the same six
features. For scale, the entire distance block that v2.5 was built around is
worth about 0.004 of method log loss.

### It is not under-fitting

The obvious explanation — the deployed method params (`max_depth` 4,
`min_child_weight` 60 on a six-class problem) are too conservative, and a
linear patch on any informative direction recovers the shortfall — is testable
and false:

| config | raw 3-class ll | + the six corrections | **recoverable** |
|---|---|---|---|
| deployed | 0.98375 | 0.97943 | **−0.00483** |
| min_child_weight 20 | 0.98341 | 0.97913 | −0.00478 |
| depth 6, mcw 20 | 0.98383 | 0.97880 | −0.00549 |
| depth 5, lr 0.015 | **0.98304** | 0.97868 | −0.00483 |

More capacity buys −0.0007 of raw log loss and leaves the recoverable gain
**exactly where it was**. The trees are not too small to fit these directions;
they are not fitting them. Note also that `is_womens` and `kd_per15_sum` both
have *negative* leave-one-out damage in the method model — the model does worse
with them than without, while a one-parameter linear term on the same column is
the largest available gain. That is a specific, diagnosable failure, not a
capacity ceiling.

---

## Verdict

| | winner model | method model |
|---|---|---|
| features | 55 | 61 |
| tests run | 2,631 | 157 |
| survive BH at q=0.10 | **0** | **17** |
| p-value distribution | quieter than the null | 6× enriched on the finish axis |
| independent findings | none | 6 |
| worth, leave-one-year-out | — | −0.0048 log loss, 0.49% |
| worth, **fitted prospectively** | — | **+0.0024 — it hurts** |
| reproduces on seed 13 | yes (0/101) | yes (18/157, −0.00508) |
| explained by under-fitting | n/a | no |
| feature set too large | **no** — pruning costs +0.011 to +0.016 | untested, expect the same |

**If you change one thing: nothing, for now.** The six finish-axis corrections
were built and tested — see `METHOD_CORRECTION.md` — and they **do not survive
a prospective test**. Refitting the feature choice and the coefficients on
earlier years only and applying forward makes the model *worse*
(+0.00241 mlogloss, P(helps) = 0.139). The −0.0048 above is a leave-one-year-out
number, and LOYO fits 2019's correction using 2020–2026. Every variant that
works needs the feature list handed to it, and that list was chosen on the full
walk-forward. A single honest split confirms it: the two halves of the
walk-forward agree on two of six features.

What still stands is the screen: on the fitted sample the method model really
does fit these directions worse than a one-parameter linear term does, and more
capacity does not close the gap. That is a real property of the model. It is
just not a fix that is estimable at n ≈ 6,200 with 61 candidates and a stepwise
search.

**If you change nothing:** the winner model does not need it. It is the most
thoroughly null result in this repo, and it was worth measuring precisely
because the intuition that started it was so reasonable.

---

*Companions: `AGE_AUDIT.md`, whose interaction finding is qualified above, and
`METHOD_CORRECTION.md`, which is the attempt to ship the method finding and the
measurements that say not to.*
