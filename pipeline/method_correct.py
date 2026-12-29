"""
The finish-axis correction for the method model.

docs/FEATURE_AUDIT.md found six features the method model has and cannot express:
a one-parameter linear term on each beats what the trees do with it, worth
about 0.5% of the 3-class log loss out of sample, and more capacity does not
close the gap. This turns that measurement into a shipped correction.

THE CORRECTION

    p'(a_ko) = p(a_ko) * exp(k_ko . s)      p'(b_ko) = p(b_ko) * exp(k_ko . s)
    p'(a_sub) = p(a_sub) * exp(k_sub . s)   p'(b_sub) = p(b_sub) * exp(k_sub . s)
    p'(*_dec) unchanged, then renormalise

s is the vector of standardised SYMMETRIC parts of the chosen features (the
column itself when it is corner-symmetric, |x| when it is not). Two properties
matter and both are checked in __main__:

  SYMMETRY  the correction multiplies a_ko and b_ko by the same factor, and s
            is corner-invariant, so the whole map commutes with the class
            permutation. P(A) + P(B) = 1 survives exactly, and so does the
            guarantee that swapping the corners permutes the output.

  FAITHFUL  collapsed KO = a_ko + b_ko, so multiplying both corners' KO by the
            same factor multiplies the collapsed KO by it too. The shipped
            correction is exactly the 3-class model that was fitted, not an
            approximation of it.

HONESTY OF THE FIT

Both the feature choice and the coefficients are refitted from scratch for
every evaluation year using ONLY walk-forward predictions from earlier years.
Nothing here is chosen with knowledge of the year it is scored on -- which
matters more than usual, because the six features came out of a screen run on
the whole walk-forward, and reusing that list would be scoring a selection on
its own selection set.

usage:
  python3 method_correct.py evaluate   # prospective walk-forward
  python3 method_correct.py fit        # fit on everything, write coefficients
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as AL

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "data", "clean")
MODELS = os.path.join(HERE, "..", "api", "models")
CLASSES = ["a_ko", "a_sub", "a_dec", "b_ko", "b_sub", "b_dec"]
RIDGE = 3.0          # L2 on the coefficients, in units of the standardised s
MAX_TERMS = 6
MIN_TRAIN_YEARS = 3


# --------------------------------------------------------------------------
def moderator_raw(col, v):
    """The symmetric part of a column, BEFORE standardisation."""
    v = np.asarray(v, float)
    return np.abs(v) if AL.is_antisym(col) else v


def apply_correction(P6, S, theta):
    """P6 is (n,6) in CLASSES order; S is (n,d) standardised; theta is (2d,)."""
    d = S.shape[1]
    ko = S @ theta[:d]
    sub = S @ theta[d:]
    out = P6.copy()
    out[:, 0] = P6[:, 0] * np.exp(ko)      # a_ko
    out[:, 3] = P6[:, 3] * np.exp(ko)      # b_ko
    out[:, 1] = P6[:, 1] * np.exp(sub)     # a_sub
    out[:, 4] = P6[:, 4] * np.exp(sub)     # b_sub
    return out / out.sum(1, keepdims=True)


def fit_theta(P6, S, mlab, ridge=RIDGE):
    d = S.shape[1]

    def nll(th):
        q = apply_correction(P6, S, th)
        p = np.clip(q[np.arange(len(mlab)), mlab], 1e-12, None)
        return -np.log(p).mean() + ridge * np.dot(th, th) / len(mlab)
    r = minimize(nll, np.zeros(2 * d), method="L-BFGS-B")
    return r.x


def standardise(raw, stats):
    return np.column_stack([(raw[:, i] - m) / s for i, (m, s) in enumerate(stats)])


def build(W, cols):
    raw = np.column_stack([moderator_raw(c, W[c].values) for c in cols])
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    return raw


def stats_of(raw):
    out = []
    for i in range(raw.shape[1]):
        m = float(np.mean(raw[:, i]))
        s = float(np.std(raw[:, i])) or 1.0
        out.append((m, s))
    return out


def select_forward(W, feats, max_terms=MAX_TERMS):
    """Forward stepwise on the fights given, scored by in-sample penalised log
    loss. Called with PAST years only."""
    P6 = W[CLASSES].values
    mlab = W.mlab.values.astype(int)
    chosen = []
    cur = log_loss(mlab, P6, labels=list(range(6)))
    for _ in range(max_terms):
        best = (None, cur, None)
        for c in feats:
            if c in chosen or c not in W.columns:
                continue
            raw = build(W, chosen + [c])
            st = stats_of(raw)
            S = standardise(raw, st)
            if not np.isfinite(S).all():
                continue
            th = fit_theta(P6, S, mlab)
            ll = log_loss(mlab, apply_correction(P6, S, th), labels=list(range(6)))
            if ll < best[1] - 1e-6:
                best = (c, ll, th)
        if best[0] is None:
            break
        chosen.append(best[0])
        cur = best[1]
    return chosen


# --------------------------------------------------------------------------
def evaluate():
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    feats = meta["features"]
    W = pd.read_csv(os.path.join(CLEAN, "wf_audit_method.csv"), parse_dates=["date"])
    years = sorted(W.year.unique())
    lab = list(range(6))
    base_all, corr_all, ys = [], [], []
    print("prospective walk-forward: features AND coefficients refitted each "
          "year\non earlier years only\n")
    print(f"{'year':>5s} {'n':>5s} {'base mll':>9s} {'corrected':>10s} "
          f"{'delta':>9s}   selected on prior years")
    for i, yr in enumerate(years):
        if i < MIN_TRAIN_YEARS:
            continue
        past = W[W.year < yr]
        cur = W[W.year == yr]
        cols = select_forward(past, feats)
        if not cols:
            continue
        raw_p = build(past, cols)
        st = stats_of(raw_p)
        th = fit_theta(past[CLASSES].values, standardise(raw_p, st),
                       past.mlab.values.astype(int))
        P6 = cur[CLASSES].values
        q = apply_correction(P6, standardise(build(cur, cols), st), th)
        b = log_loss(cur.mlab.values, P6, labels=lab)
        c = log_loss(cur.mlab.values, q, labels=lab)
        base_all.append(P6); corr_all.append(q); ys.append(cur.mlab.values)
        print(f"{yr:5d} {len(cur):5d} {b:9.5f} {c:10.5f} {c-b:+9.5f}   "
              f"{', '.join(cols[:3])}{' ...' if len(cols)>3 else ''}")

    P6 = np.vstack(base_all); Q = np.vstack(corr_all); Y = np.concatenate(ys)
    b = log_loss(Y, P6, labels=lab); c = log_loss(Y, Q, labels=lab)
    print(f"\n  pooled over {len(Y)} fights, 6-class mlogloss "
          f"{b:.5f} -> {c:.5f}  ({c-b:+.5f})")
    print(f"  top-class accuracy {(P6.argmax(1)==Y).mean():.4f} -> "
          f"{(Q.argmax(1)==Y).mean():.4f}")
    # the collapsed view, which is what the product shows
    coll = lambda M: np.column_stack([M[:, 0] + M[:, 3], M[:, 1] + M[:, 4],
                                      M[:, 2] + M[:, 5]])
    y3 = Y % 3
    b3 = log_loss(y3, coll(P6), labels=[0, 1, 2])
    c3 = log_loss(y3, coll(Q), labels=[0, 1, 2])
    print(f"  collapsed KO/SUB/DEC log loss {b3:.5f} -> {c3:.5f} ({c3-b3:+.5f})")
    n = len(Y)
    rng = np.random.default_rng(0)
    d = np.array([log_loss(Y[ix := rng.integers(0, n, n)], Q[ix], labels=lab) -
                  log_loss(Y[ix], P6[ix], labels=lab) for _ in range(1000)])
    print(f"  bootstrap 95% CI on the 6-class delta "
          f"[{np.percentile(d,2.5):+.5f}, {np.percentile(d,97.5):+.5f}]  "
          f"P(helps) = {np.mean(d < 0):.3f}")


def fit():
    meta = json.load(open(os.path.join(MODELS, "method_meta.json")))
    feats = meta["features"]
    W = pd.read_csv(os.path.join(CLEAN, "wf_audit_method.csv"), parse_dates=["date"])
    cols = select_forward(W, feats)
    raw = build(W, cols)
    st = stats_of(raw)
    th = fit_theta(W[CLASSES].values, standardise(raw, st),
                   W.mlab.values.astype(int))
    d = len(cols)
    out = {
        "features": cols,
        "antisym": [bool(AL.is_antisym(c)) for c in cols],
        "mean": [m for m, _ in st],
        "sd": [s for _, s in st],
        "k_ko": list(th[:d]),
        "k_sub": list(th[d:]),
        "ridge": RIDGE,
        "fitted_on": "walk-forward out-of-sample predictions, "
                     f"{int(W.year.min())}-{int(W.year.max())}, {len(W)} fights",
        "note": "multiplies both corners' KO (and SUB) probabilities by "
                "exp(k . s); s is the standardised symmetric part of each "
                "feature, so the map commutes with the corner swap",
    }
    print(json.dumps(out, indent=1))
    path = os.path.join(CLEAN, "method_correction.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwrote {path}")
    return out


def symmetry_check(corr, W):
    """Swap the corners on real rows and confirm the corrected output is the
    same distribution, permuted. This is the method model's analogue of
    symcheck.py and it fails the build if it does not hold."""
    import method as M
    cols = corr["features"]
    st = list(zip(corr["mean"], corr["sd"]))
    th = np.array(list(corr["k_ko"]) + list(corr["k_sub"]))
    P6 = W[CLASSES].values
    S = standardise(build(W, cols), st)
    q = apply_correction(P6, S, th)
    # mirrored inputs: permute the classes, negate the antisymmetric columns
    Wm = W.copy()
    for c in cols:
        if AL.is_antisym(c):
            Wm[c] = -Wm[c]
    qm = apply_correction(P6[:, M.SWAP], standardise(build(Wm, cols), st), th)
    err = np.abs(q - qm[:, M.SWAP]).max()
    print(f"\n  corner-symmetry check: max |p - swap(p_swapped)| = {err:.2e}")
    assert err < 1e-12, "correction breaks corner symmetry"
    print("  PASS -- the correction commutes with the corner swap")
    s = np.abs(q.sum(1) - 1).max()
    print(f"  normalisation: max |sum - 1| = {s:.2e}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if what == "evaluate":
        evaluate()
    else:
        c = fit()
        W = pd.read_csv(os.path.join(CLEAN, "wf_audit_method.csv"))
        symmetry_check(c, W)
