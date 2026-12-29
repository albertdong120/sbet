"""
Shared machinery for the per-feature audits.

The question every test below answers is the same one the age audit asked, and
it is NOT "is this feature important". It is: given what the model already
does, is there a systematic correction on this feature that the results
support? A feature can be enormously important and perfectly weighted (age), or
barely used and still mis-weighted.

The unit of evidence is k, fitted in

    logit(p_corrected) = logit(p_model) + k * z(feature)

on out-of-sample walk-forward predictions. k = 0 means the model has already
extracted everything this feature says. k != 0 means it has not, and the sign
says which way.

THREE THINGS THAT WILL BITE YOU HERE, all of which cost real findings:

1. CORNER SYMMETRY. Every fight is scored in both orderings, so each fight is
   two rows and the pooled mean prediction is exactly 0.5 by construction.
   Anything you compute on the pooled set that depends on the base rate is
   meaningless; bootstrap resampling must draw fights, not rows.

2. MULTIPLE TESTING. Fifty-five features tested at p < 0.05 produce about
   three significant results from noise alone. Benjamini-Hochberg on the
   bootstrap p-values is applied to every screen, and the raw p-values are
   printed beside the corrected ones so the damage is visible.

3. THE FEATURE'S OWN SYMMETRY, which dictates what may even be tested.
   P(A beats B) + P(B beats A) = 1 is a guarantee this codebase enforces and
   checks on every build, so any correction added to the winner log-odds must
   itself negate when the corners swap. That has a consequence people miss:

     - An ANTISYMMETRIC column (`_diff` and friends) can carry a level
       correction, k * x. This is the "is the loading wrong" test.
     - A SYMMETRIC column (`_sum`, age_max, sched_rounds, div_ordinal) CANNOT.
       Adding k * age_max to the log-odds would make P(A) + P(B) != 1. There is
       no such thing as a first-order winner correction on a symmetric feature,
       and fitting one anyway produces a number that looks like evidence and is
       not.

   So symmetric features get a different question, and it is the more useful
   one anyway: does the model's CONFIDENCE need rescaling in the region this
   feature marks out? That correction is g * logit(p) * s(x), which is
   antisymmetric because logit(p) is, provided the moderator s(x) is symmetric.
   Both kinds of column can carry it:

     - symmetric column:      s(x) = x, centred
     - antisymmetric column:  s(x) = |x|, centred  ("how lopsided is this
                              matchup on this axis")

   Every feature therefore gets the confidence test; only antisymmetric
   features additionally get the level test. The age audit's finding was a
   confidence-style defect wearing a level-test disguise, which is why the flat
   level test on age_diff read as fine while the age_max interaction paid.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import featurize as FZ

SYMMETRIC = set(FZ.SYMMETRIC)
ANTISYM_EXTRA = set(FZ.ANTISYM_EXTRA)


def is_antisym(col: str) -> bool:
    """Exactly the rule train.mirror applies, so the screen and the model
    cannot disagree about what a column does under a corner swap."""
    if col in SYMMETRIC:
        return False
    return col.endswith("_diff") or col in ANTISYM_EXTRA


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_k(z, x, y, bound=3.0):
    """Best single coefficient on x added to a fixed log-odds offset z."""
    ok = np.isfinite(x)
    if ok.sum() < 50:
        return 0.0, np.nan
    z, x, y = z[ok], x[ok], y[ok]

    def nll(k):
        p = np.clip(sig(z + k * x), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

    r = minimize_scalar(nll, bounds=(-bound, bound), method="bounded",
                        options={"xatol": 1e-7})
    return float(r.x), float(r.fun)


def pair_index(fight_id):
    """Row indices grouped into (fight, mirror) pairs, for bootstrapping over
    fights rather than rows. Returns (order, pairs)."""
    o = np.argsort(fight_id, kind="stable")
    fid = np.asarray(fight_id)[o]
    st = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
    cnt = np.diff(np.r_[st, len(fid)])
    st = st[cnt == 2]
    return o, st[:, None] + np.arange(2)[None, :]


def boot_k(z, x, y, fight_id, n=400, seed=0):
    """Bootstrap k over fights. Returns the draws."""
    rng = np.random.default_rng(seed)
    o, pairs = pair_index(fight_id)
    zz, xx, yy = z[o], x[o], y[o]
    nf = len(pairs)
    out = np.empty(n)
    for i in range(n):
        idx = pairs[rng.integers(0, nf, nf)].ravel()
        out[i] = fit_k(zz[idx], xx[idx], yy[idx])[0]
    return out


def two_sided_p(boot, null=0.0):
    """Bootstrap two-sided p-value for k != null, floored at the resolution the
    number of draws can actually support (never reported as exactly 0)."""
    n = len(boot)
    frac = float(np.mean(boot > null))
    p = 2 * min(frac, 1 - frac)
    return max(p, 1.0 / n)


def benjamini_hochberg(pvals, q=0.10):
    """Returns (rejected, qvalues). Standard BH step-up."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    qv = ranked * n / np.arange(1, n + 1)
    qv = np.minimum.accumulate(qv[::-1])[::-1]     # monotone
    out = np.empty(n)
    out[order] = np.clip(qv, 0, 1)
    return out <= q, out


def loyo_delta(C, x, base_ll, ycol="y", pcol="p", yearcol="year"):
    """Leave-one-year-out delta log loss from the fitted correction. This is
    the honest 'would it have helped' number: k for each year is fitted only
    on the other years."""
    from sklearn.metrics import log_loss
    z = logit(C[pcol].values)
    y = C[ycol].values
    ok = np.isfinite(x)
    if ok.sum() < 200:
        return np.nan
    oof = C[pcol].values.copy()
    for yr in np.unique(C[yearcol].values):
        m = (C[yearcol].values == yr) & ok
        tr = (~(C[yearcol].values == yr)) & ok
        if m.sum() < 20 or tr.sum() < 200:
            continue
        k, _ = fit_k(z[tr], x[tr], y[tr])
        oof[m] = sig(z[m] + k * x[m])
    return float(log_loss(y, np.clip(oof, 1e-9, 1 - 1e-9)) - base_ll)


def zscore(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    if not np.isfinite(s) or s == 0:
        return np.zeros_like(v), 0.0
    return (v - np.nanmean(v)) / s, float(s)


def moderator(col, v):
    """The SYMMETRIC quantity this column contributes, standardised.

    Used as s(x) in the confidence correction g * logit(p) * s(x). It must be
    invariant to a corner swap or the correction breaks P(A) + P(B) = 1.
    """
    v = np.asarray(v, float)
    s = np.abs(v) if is_antisym(col) else v
    z, sd = zscore(s)
    return np.nan_to_num(z, nan=0.0), sd


def level_x(col, v):
    """The ANTISYMMETRIC quantity for the level correction k * x, or None if
    the column is symmetric and no such correction is admissible."""
    if not is_antisym(col):
        return None, 0.0
    v = np.asarray(v, float)
    # scale only, never centre: subtracting a mean from an antisymmetric column
    # would add a constant to the log-odds and break P(A) + P(B) = 1. On the
    # mirrored set the mean is already exactly 0, so this is also a no-op --
    # but relying on that silently is how the guarantee gets lost later.
    sd = np.nanstd(v)
    if not np.isfinite(sd) or sd == 0:
        return None, 0.0
    return np.nan_to_num(v / sd, nan=0.0), float(sd)
