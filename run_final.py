"""Step 7: the single final test run (Dec 8-31). Run ONCE, after steps 3-5 are finished and every choice is written down.

    python run_final.py --confirm [--checkpoints T30 T360]
    python run_final.py --rehearsal --models logreg   # dry run on development data only (never loads the test rows)

For each checkpoint and model: train on ALL development rows with the tuned parameters (config seeds; majority once),
predict the test period, score ROC-AUC, PR-AUC, PR-lift and Brier, and add a bootstrap 95% confidence interval
(config final.bootstrap_resamples resamples of the test flights, the same resamples for every model; the interval is for
the mean over seeds). Nothing here may change a model, parameter or feature.

Output (config final.output_dir, default results/final/):
    choices_<ckpts>.json          models, parameters, seeds, git commit - written BEFORE the test rows are touched
    preds/<ckpt>_<model>_<seed>.npy   test probabilities (a crashed run resumes from these without retraining)
    test_<ckpt>_runs.csv          one row per model and seed
    test_<ckpt>.csv               per model: mean ± std over seeds, bootstrap 95% CI, CV rank vs test rank
The script refuses to run if test_<ckpt>.csv already exists: the test set is touched once.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

from model.config import cfg  # noqa: E402
from model.data import Xy, checkpoints, load  # noqa: E402
from model.folds import subsample  # noqa: E402
from model.metrics import score  # noqa: E402
from model.models import MODELS, build, train_subsample, uses_seed  # noqa: E402

METRICS = ["roc_auc", "pr_auc", "pr_lift", "brier"]


def _chunk(seed, chunk_id, size, y, P):
    rng = np.random.default_rng([seed, chunk_id])
    n = len(y)
    out = np.empty((size, len(P), 4))
    for i in range(size):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        base = yb.mean()
        for r, p in enumerate(P):
            pb = p[idx]
            ap = average_precision_score(yb, pb)
            out[i, r] = (roc_auc_score(yb, pb), ap, ap / base, brier_score_loss(yb, pb))
    return out


def bootstrap(y, P, resamples, seed, chunk=25):
    """(resamples, 4) bootstrap distribution of the seed-averaged metrics; same resamples for every call."""
    sizes = [chunk] * (resamples // chunk) + ([resamples % chunk] if resamples % chunk else [])
    parts = Parallel(n_jobs=-1)(delayed(_chunk)(seed, i, s, y, P) for i, s in enumerate(sizes))
    return np.concatenate(parts).mean(axis=1)


def git_state():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain", "--untracked-files=no"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="required: acknowledges the test set is touched once")
    ap.add_argument("--rehearsal", action="store_true",
                    help="dry run on development data only (last 21 dev days act as the test period, 50 bootstrap resamples); "
                         "writes to results/final_rehearsal and never loads the real test rows")
    ap.add_argument("--checkpoints", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    a = ap.parse_args()
    if not a.confirm and not a.rehearsal:
        sys.exit("refusing to run without --confirm: this scores the test period, which must happen once, after all choices are fixed")
    fc = cfg()["final"]
    out = os.path.join(ROOT, fc["output_dir"] + ("_rehearsal" if a.rehearsal else ""))
    resamples = min(fc["bootstrap_resamples"], 50) if a.rehearsal else fc["bootstrap_resamples"]
    ckpts = a.checkpoints or checkpoints()
    models = a.models or MODELS
    seeds = cfg()["seeds"]
    for ck in ([] if a.rehearsal else ckpts):
        if os.path.exists(os.path.join(out, f"test_{ck}.csv")):
            sys.exit(f"{out}/test_{ck}.csv exists: the test set was already scored and must not be rerun")
    os.makedirs(os.path.join(out, "preds"), exist_ok=True)

    from common import cv_results, tuned_params
    tuned = {ck: tuned_params(ck) for ck in ckpts}
    for ck in ckpts:
        miss = [m for m in models if m != "majority" and m not in tuned[ck]]
        if miss:
            sys.exit(f"no tuned parameters for {miss} at {ck}: finish tuning (Step 3) first")
    choices = {"written_utc": datetime.now(timezone.utc).isoformat(), "git": git_state(), "models": models, "seeds": seeds,
               "checkpoints": ckpts, "tuned_params": tuned, "bootstrap": {"resamples": resamples, "seed": fc["bootstrap_seed"]}, "rehearsal": a.rehearsal}
    path = os.path.join(out, "choices_" + "_".join(ckpts) + ".json")
    if not os.path.exists(path):
        json.dump(choices, open(path, "w"), indent=2)
    print("choices written to", os.path.relpath(path, ROOT))

    cv = cv_results("tuned")
    for ck in ckpts:
        d = load(ck, final=not a.rehearsal)
        X, y = Xy(d)
        if a.rehearsal:
            t = d["sched_dep_utc"]
            cut = t.max() - pd.Timedelta(days=21)
            dev = np.flatnonzero((t < cut - pd.Timedelta(days=1)).to_numpy())
            test = np.flatnonzero((t >= cut).to_numpy())
        else:
            dev = np.flatnonzero((d.split == "dev").to_numpy())
            test = np.flatnonzero((d.split == "test").to_numpy())
        assert len(test) and not set(dev) & set(test), "dev and test rows must be disjoint"
        assert (d["sched_dep_utc"].iloc[test].min() > d["sched_dep_utc"].iloc[dev].max()), "test must be later than every development flight"
        yt = y[test]
        print(f"\n=== {ck}: train on {len(dev):,} development flights, test {len(test):,} flights, LATE rate {yt.mean():.4f}")
        runs, probs = [], {}
        for name in models:
            for seed in (seeds if uses_seed(name) else seeds[:1]):
                pf = os.path.join(out, "preds", f"{ck}_{name}_{seed}.npy")
                fit_s = float("nan")
                if os.path.exists(pf):
                    p = np.load(pf)
                else:
                    tr = subsample(dev, train_subsample(name), seed)
                    pipe = build(name, seed=seed, params=tuned[ck].get(name, {}))
                    t0 = time.time()
                    pipe.fit(X.iloc[tr], y[tr])
                    fit_s = time.time() - t0
                    p = pipe.predict_proba(X.iloc[test])[:, 1]
                    np.save(pf, p)
                m = score(yt, p)
                runs.append({"checkpoint": ck, "model": name, "seed": seed, **m, "fit_seconds": round(fit_s, 1)})
                probs.setdefault(name, []).append(p)
                print(f"{ck} {name:18s} seed {seed}: ROC {m['roc_auc']:.4f} PR {m['pr_auc']:.4f} lift {m['pr_lift']:.2f} Brier {m['brier']:.4f} ({fit_s:.0f}s)")
        r = pd.DataFrame(runs)
        r.to_csv(os.path.join(out, f"test_{ck}_runs.csv"), index=False)

        rows = []
        for name in models:
            g = r[r.model == name]
            B = bootstrap(yt, probs[name], resamples, fc["bootstrap_seed"])
            row = {"checkpoint": ck, "model": name, "seeds": len(g), "n_test": len(yt), "test_base_rate": float(yt.mean())}
            for i, mname in enumerate(METRICS):
                row[mname] = g[mname].mean()
                row[f"{mname}_std"] = g[mname].std() if len(g) > 1 else 0.0
                row[f"{mname}_ci_low"], row[f"{mname}_ci_high"] = np.percentile(B[:, i], [2.5, 97.5])
            rows.append(row)
        t = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
        t["test_rank_roc"] = np.arange(1, len(t) + 1)
        cvm = cv[cv.checkpoint == ck].groupby("model").roc_auc.mean()
        t["cv_roc_auc"] = t.model.map(cvm)
        t["cv_rank_roc"] = t.cv_roc_auc.rank(ascending=False, method="min").astype("Int64")
        t.to_csv(os.path.join(out, f"test_{ck}.csv"), index=False)
        print("\n" + t[["model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc", "pr_lift", "brier",
                       "cv_roc_auc", "cv_rank_roc", "test_rank_roc"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
