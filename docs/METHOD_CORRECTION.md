# The finish-axis correction: built, tested, not shipped

**Verdict: do not ship it. The −0.0048 gain in `FEATURE_AUDIT.md` does not
survive an honest prospective test, and the reason is instructive.**

`FEATURE_AUDIT.md` found six features the method model appears to under-use on
the KO/SUB/DEC axis, worth −0.0048 leave-one-year-out. This document is the
attempt to turn that into a shipped correction, and the measurements that say
not to.

```bash
python3 pipeline/method_correct.py evaluate   # prospective walk-forward
python3 pipeline/method_correct.py fit        # coefficients, + symmetry check
python3 pipeline/method_correct_diag.py       # why it fails
```

## What was built

    p'(a_ko)  = p(a_ko)  * exp(k_ko  . s)     p'(b_ko)  = p(b_ko)  * exp(k_ko  . s)
    p'(a_sub) = p(a_sub) * exp(k_sub . s)     p'(b_sub) = p(b_sub) * exp(k_sub . s)
    decisions unchanged, then renormalise

`s` is the standardised symmetric part of each chosen feature — the column
itself when it is corner-symmetric, `|x|` when it is not. Two properties hold
by construction and are asserted in `method_correct.symmetry_check`:

- **Corner symmetry is exact.** Both corners' KO probabilities are multiplied
  by the same factor and `s` is corner-invariant, so the map commutes with the
  class permutation. Measured `max |p − swap(p_swapped)| < 1e-12`.
- **It is faithful to what was fitted.** Collapsed KO is `a_ko + b_ko`, so
  scaling both corners scales the collapsed class by the same factor. The
  shipped object is exactly the 3-class model that was measured, not an
  approximation.

The mechanics are fine. The statistics are not.

## The test that matters

Refit the feature choice **and** the coefficients for every evaluation year
using only walk-forward predictions from **earlier** years, then apply to that
year. Nothing is chosen knowing the year it is scored on.

| year | n | base mlogloss | corrected | Δ |
|---|---|---|---|---|
| 2018 | 521 | 1.62592 | 1.62621 | +0.00029 |
| 2019 | 552 | 1.60074 | 1.61129 | +0.01055 |
| 2020 | 490 | 1.61267 | 1.62507 | +0.01240 |
| 2021 | 544 | 1.63915 | 1.65804 | +0.01890 |
| 2022 | 581 | 1.65686 | 1.64802 | −0.00884 |
| 2023 | 578 | 1.65025 | 1.64592 | −0.00433 |
| 2024 | 591 | 1.55406 | 1.54990 | −0.00416 |
| 2025 | 594 | 1.58980 | 1.59097 | +0.00117 |
| 2026 | 341 | 1.55731 | 1.55323 | −0.00408 |

**Pooled: 1.61163 → 1.61404, +0.00241. 95% CI [−0.00167, +0.00693].
P(helps) = 0.139.** It makes the model worse.

## Why the two numbers disagree

Leave-one-year-out fits the correction for 2019 using 2020–2026. Prospective
fitting cannot. Both numbers are correct; only the second one describes
deploying anything.

The diagnosis, from `method_correct_diag.py`:

| variant | Δ mlogloss | 95% CI | P(helps) |
|---|---|---|---|
| select + fit prospectively (**the honest baseline**) | **+0.00241** | [−0.00194, +0.00679] | 0.145 |
| feature list frozen to the audit six *(leaks the future)* | −0.00283 | [−0.00665, +0.00104] | 0.928 |
| frozen six, ridge 30 | −0.00357 | [−0.00695, −0.00019] | 0.980 |
| frozen six, ridge 100 | −0.00390 | [−0.00662, −0.00118] | 0.997 |
| prospective, at most 2 terms | −0.00004 | [−0.00307, +0.00316] | 0.493 |
| prospective, 6+ years of history required | −0.00016 | [−0.00488, +0.00465] | 0.532 |
| is_womens alone, frozen | −0.00079 | [−0.00284, +0.00159] | 0.742 |

**Every version that works needs the feature list handed to it.** That list was
chosen on the full walk-forward, so freezing it leaks exactly the information
the prospective test is trying to withhold. Discovering the list from past data
alone — which is all a deployed system can do — does not work, at any ridge, at
any history length, at any number of terms.

And a single honest split, choosing the features once on one half of the
walk-forward and applying to the other:

| | select n | eval n | Δ | 95% CI | P(helps) |
|---|---|---|---|---|---|
| first half → second half | 2,992 | 3,229 | **+0.00064** | [−0.00458, +0.00604] | 0.425 |
| second half → first half | 3,229 | 2,992 | −0.00189 | [−0.00700, +0.00264] | 0.805 |

Neither direction is significant, and the two halves choose almost disjoint
feature sets:

- first half picks `is_womens, ko_pressure_x_rounds, layoff_days_diff,
  avg_fight_mins_sum, sub_att_per15_sum, elo_peak_str_diff`
- second half picks `avg_fight_mins_sum, kd_per15_sum, elo_diff,
  layoff_days_diff, reach_diff, td_per15_sum`

Two features in common out of six. **"The six features" are not a stable set** —
they are whichever six happened to win a stepwise contest on the sample they
were run on.

## What survives, and what does not

**Does not survive:** the claim that the method model has six identifiable
mis-weighted features worth 0.5% of its log loss, and any version of shipping
that as a correction. `FEATURE_AUDIT.md` has been amended accordingly.

**Still stands:** the screen itself. On the fitted sample the method model
really does fit these directions worse than a one-parameter linear term does,
the p-values survive global and per-year calibration confounds, and more tree
capacity does not close the gap. That is a real property of the model. What
does not follow is that the specific correction is estimable from the data
available — a defect can be genuine and still not be reliably fixable at
n ≈ 6,200 fights with 61 candidate features and a stepwise search.

The honest summary of the whole audit is now:

| | winner model | method model |
|---|---|---|
| detectable mis-weighting | none, on 2,631 tests | present on the finish axis |
| a correction that pays prospectively | n/a | **no** |

## If you want to chase it anyway

The failure mode is selection instability, not a missing effect, so the moves
that would help are the ones that remove the selection step:

1. **Pin a feature on a prior, not a search.** `is_womens` is the only column
   that both halves agree on and the only one with an argument from outside the
   data — women's divisions genuinely have a different finish mix. Frozen and
   alone it is −0.00079 with P(helps) = 0.74: not significant, but it is the
   one candidate whose selection is not circular. It would need a prospective
   season or two to earn its place.
2. **Give the trees the interaction directly** rather than correcting their
   output — a `is_womens × ko_pressure` style column inside the method model,
   pinned the way `extra_rounds` is pinned, so no selection contest is run at
   all.
3. **Wait for data.** The effect size being argued about is ~0.003 of mlogloss
   against a per-year noise of ~0.01. Nine walk-forward years cannot resolve
   that, and no amount of cleverness on this sample will.

Nothing in the deployed pipeline was changed. `method_correct.py` is kept
because the negative result is worth being able to re-run, not because it is
wired into anything.
