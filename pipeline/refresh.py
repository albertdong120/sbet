"""
The weekly job. One command, end to end:

    api/.venv/bin/python pipeline/refresh.py

  1. re-fetch the mirror and the odds
  2. top up the archive with fights it is missing, then reparse (+ join odds)
  3. rebuild Elo + as-of-date features
  4. check corner symmetry
  5. retrain: winner model, then method model; duration model alongside
  6. rebuild the scoreboards and reports
  7. KEEP THE NEW MODEL ONLY IF IT DID NOT GET WORSE
  8. export the fighter states

Step 7 is the guard rail. An automated pipeline that silently ships a worse
model every week is strictly worse than no automation at all. api/models and
api/reports are copied aside first and put back on a regression or if any
script fails.

The comparison is made on the fights BOTH walk-forwards scored. A refresh adds
fights, and a hard month would otherwise read as a worse model (or an easy one
hide a regression).

Step 8 runs either way. Fighter states -- records, Elo, recent form -- are data,
not model weights, so a rejected retrain is no reason to serve stale ones.

Step 4 is the other gate. Every feature has to be either unchanged or negated
when the corners swap; the classification is a list a human maintains, and when
it drifted, three real features were fed to the model arguing both ways at
once. symcheck.py verifies the list against actual rows, and a mismatch stops
the run BEFORE training bakes it in.
"""
from __future__ import annotations
import os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "api", "models")
REPORTS = os.path.join(HERE, "..", "api", "reports")
CLEAN = os.path.join(HERE, "..", "data", "clean")
TOLERANCE = 0.005          # log loss we are willing to lose before refusing


class StepFailed(RuntimeError):
    pass


def run(script: str):
    """Run one script to completion; its output is printed in one block so the
    parallel chains stay readable."""
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"\n----- {script}\n{r.stdout}", flush=True)
    if r.returncode != 0:
        raise StepFailed(f"{script} exited with {r.returncode}")


def chain(*scripts):
    for s in scripts:
        run(s)


def parallel(*chains):
    """Run independent chains side by side; raise if any of them failed."""
    with ThreadPoolExecutor(len(chains)) as ex:
        for f in [ex.submit(chain, *c) for c in chains]:
            f.result()


def same_fight_logloss(old_csv, new_csv):
    """(n, old, new) walk-forward log loss over the fights both runs scored."""
    import numpy as np
    import pandas as pd
    if not (os.path.exists(old_csv) and os.path.exists(new_csv)):
        return None
    cols = ["fight_id", "y", "p"]
    d = pd.read_csv(old_csv)[cols].merge(pd.read_csv(new_csv)[cols], on="fight_id",
                                         suffixes=("_old", "_new"))
    if d.empty:
        return None

    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(d.y_new * np.log(p) + (1 - d.y_new) * np.log(1 - p)).mean())
    return len(d), ll(d.p_old), ll(d.p_new)


def main():
    sys.path.insert(0, HERE)
    import fetch, topup, parse, odds, export_state

    backup = tempfile.mkdtemp(prefix="sbet-refresh-")
    for name, src in (("models", MODELS), ("reports", REPORTS)):
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(backup, name))
    print(f"[0/8] current models and reports backed up to {backup}")

    def restore():
        for name, dst in (("models", MODELS), ("reports", REPORTS)):
            src = os.path.join(backup, name)
            if os.path.isdir(src):
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
        print(f"      restored the previous models and reports from {backup}")

    print("[1/8] fetching raw data")
    fetch.main()
    print("[2/8] topping up the archive, then parsing")
    topup.build()
    parse.build()
    odds.build()
    try:
        import method_odds
        method_odds.build()
    except Exception as e:                      # props are optional
        print(f"  method odds unavailable ({e}); prop scoreboard will be stale")

    try:
        print("[3/8] features + ratings")
        run("featurize.py")
        print("[4/8] corner-symmetry check")
        run("symcheck.py")
        print("[5/8] training (winner -> method, duration alongside)", flush=True)
        # export_model comes straight after final.py because method_final.py
        # takes its base feature list from linear.json; exporting later handed
        # it the PREVIOUS winner model's features.
        parallel(("final.py", "export_model.py", "method_final.py"),
                 ("duration_final.py", "duration_export.py"))
        print("[6/8] scoreboards and reports", flush=True)
        parallel(("method_walkforward.py", "method_eval.py"),
                 ("scoreboard.py", "audit.py", "reports.py"))
    except StepFailed as e:
        print(f"\nSTOPPING: {e}. Nothing new is shipped.")
        restore()
        return 1

    status = 0
    cmp = same_fight_logloss(os.path.join(backup, "reports", "walkforward.csv"),
                             os.path.join(CLEAN, "walkforward.csv"))
    if cmp is None:
        print("\n[7/8] no previous walk-forward to compare against; keeping the new model")
    else:
        n, old, new = cmp
        print(f"\n[7/8] walk-forward log loss on the same {n:,} fights: {old:.4f} -> {new:.4f}")
        if new > old + TOLERANCE:
            print("      REFUSING TO SHIP the retrained models. Investigate before rerunning.")
            restore()
            status = 1

    print("[8/8] exporting fighter states")
    export_state.main()
    if status == 0:
        shutil.rmtree(backup, ignore_errors=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
