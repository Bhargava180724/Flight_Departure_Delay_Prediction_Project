"""Hyper-parameter tuning on the June fold only (train Jan-May, validate June).

    python tune.py                                         # every tunable model, both checkpoints
    python tune.py --models xgboost lightgbm --checkpoints T30
    python tune.py --models logreg --checkpoints T30 --n-trials 3     # quick smoke test

Optuna with the TPE sampler and a fixed seed. Every model gets the same number of trials
(configs/modelling.json -> "tuning"). Objective: ROC-AUC on June. PR-AUC, PR-lift, Brier and fit
time are stored for every trial. The untuned (config default) June score is stored as well, so the
tuning gain can be read straight from the output.

July-November (the reported folds) and the test period are never loaded: data.load() returns
development rows and folds.tuning_fold() refuses a fold that overlaps an evaluation fold.

Output (output_dir from the config, default results/tuning/):
    <model>_<checkpoint>.csv           every trial
    <model>_<checkpoint>_default.json  untuned June score
    <model>_<checkpoint>_best.json     best trial
    tuning_summary.csv                 best vs untuned for every model and checkpoint
    optuna_<model>_<checkpoint>.db     Optuna study storage (a stopped run resumes where it stopped)
and configs/best_params_<checkpoint>.json in the format {"model": {"param": value}}, which
run_cv.py reads with --params ... --variant tuned.
"""
import argparse
import glob
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="default: every model with a search space")
    ap.add_argument("--checkpoints", nargs="+", default=None, help="default: all in feature_spec.json")
    ap.add_argument("--n-trials", type=int, default=None, help="default: config tuning.n_trials")
    ap.add_argument("--jobs", type=int, default=1, help="trials of one study run at the same time (threads; for single-threaded models)")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--config", default=None)
    return ap.parse_args()


def suggest(trial, space):
    out = {}
    for name, s in space.items():
        kind = s["type"]
        if kind == "categorical":
            out[name] = trial.suggest_categorical(name, s["choices"])
        elif kind == "int":
            out[name] = trial.suggest_int(name, s["low"], s["high"], log=s.get("log", False))
        elif kind == "float":
            out[name] = trial.suggest_float(name, s["low"], s["high"], log=s.get("log", False))
        else:
            raise ValueError(f"{name}: unknown search-space type {kind!r}")
    return out


def write_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def collect(out_dir, ckpts, pattern):
    """Rebuild best_params_<checkpoint>.json and tuning_summary.csv from the per-model files."""
    rows = []
    for ckpt in ckpts:
        best = {}
        for f in sorted(glob.glob(os.path.join(out_dir, f"*_{ckpt}_best.json"))):
            b = json.load(open(f))
            best[b["model"]] = b["params"]
            dflt = os.path.join(out_dir, f"{b['model']}_{ckpt}_default.json")
            d = json.load(open(dflt)) if os.path.exists(dflt) else {}
            rows.append({"checkpoint": ckpt, "model": b["model"], "n_trials": b["n_trials"],
                         "untuned_roc_june": d.get("roc_auc"), "tuned_roc_june": b["roc_auc"],
                         "gain_roc": None if "roc_auc" not in d else b["roc_auc"] - d["roc_auc"],
                         "untuned_pr_june": d.get("pr_auc"), "tuned_pr_june": b["pr_auc"],
                         "best_params": json.dumps(b["params"])})
        if best:
            path = pattern.format(checkpoint=ckpt)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            write_json(path, best)
    if rows:
        path = os.path.join(out_dir, "tuning_summary.csv")
        tmp = f"{path}.tmp{os.getpid()}"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, path)
        return pd.DataFrame(rows)


def main():
    a = parse_args()
    if a.data_dir:
        os.environ["FDDP_DATA"] = os.path.abspath(a.data_dir)
    if a.config:
        os.environ["FDDP_CONFIG"] = os.path.abspath(a.config)

    import optuna
    from model.config import REPO_ROOT, cfg
    from model.data import Xy, checkpoints, load
    from model.folds import subsample, tuning_fold
    from model.metrics import score
    from model.models import build, train_subsample

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tc = cfg()["tuning"]
    spaces = tc["search_spaces"]
    models = a.models or list(spaces)
    missing = [m for m in models if m not in spaces]
    if missing:
        sys.exit(f"no search space for {missing}; tunable models: {list(spaces)}")
    ckpts = a.checkpoints or checkpoints()
    n_trials = a.n_trials or tc["n_trials"]
    seed = tc["model_seed"]
    out_dir = str(REPO_ROOT / tc["output_dir"])
    pattern = str(REPO_ROOT / tc["best_params_pattern"])
    os.makedirs(out_dir, exist_ok=True)
    print(f"tuning {models} on {ckpts}: {n_trials} trials per model, TPE seed {tc['sampler_seed']}")

    for ckpt in ckpts:
        d = load(ckpt)
        X, y = Xy(d)
        fold = tuning_fold(d)
        print(f"\n=== {ckpt}: fold {fold.name}, train until {fold.train_end:%Y-%m-%d} "
              f"({len(fold.train_idx):,} rows), validate {fold.valid_start:%Y-%m-%d}..{fold.valid_end:%Y-%m-%d} "
              f"({len(fold.valid_idx):,} rows)")

        for name in models:
            storage = f"sqlite:///{os.path.join(out_dir, f'optuna_{name}_{ckpt}.db')}"
            tr = subsample(fold.train_idx, train_subsample(name), seed)

            def evaluate(params):
                pipe = build(name, seed=seed, params={**tc.get("fixed_params", {}).get(name, {}), **params})
                t0 = time.time()
                pipe.fit(X.iloc[tr], y[tr])
                fit_s = time.time() - t0
                m = score(y[fold.valid_idx], pipe.predict_proba(X.iloc[fold.valid_idx])[:, 1])
                return m, round(fit_s, 1)

            tag = f"{name}_{ckpt}"
            dflt = os.path.join(out_dir, f"{tag}_default.json")
            if not os.path.exists(dflt):
                m, fit_s = evaluate({})
                write_json(dflt, {**m, "fit_seconds": fit_s, "n_train": len(tr)})
                print(f"{ckpt} {name:18s} untuned June: ROC {m['roc_auc']:.4f}  PR {m['pr_auc']:.4f}  ({fit_s:.0f}s)")
            untuned = json.load(open(dflt))

            def objective(trial):
                params = suggest(trial, spaces[name])
                m, fit_s = evaluate(params)
                trial.set_user_attr("fit_seconds", fit_s)
                for k in ("pr_auc", "pr_lift", "brier"):
                    trial.set_user_attr(k, m[k])
                return m["roc_auc"]

            def report(study, trial):
                print(f"{ckpt} {name:18s} trial {trial.number + 1:>3d}/{n_trials}: ROC {trial.value:.4f} "
                      f"(best {study.best_value:.4f}, untuned {untuned['roc_auc']:.4f})  "
                      f"{trial.user_attrs['fit_seconds']:.0f}s")

            study = optuna.create_study(direction="maximize", study_name=tag, storage=storage, load_if_exists=True,
                                        sampler=optuna.samplers.TPESampler(seed=tc["sampler_seed"]))
            states = (optuna.trial.TrialState.COMPLETE,)
            left = n_trials - len(study.get_trials(states=states))
            if left > 0:
                study.optimize(objective, n_trials=left, n_jobs=a.jobs, callbacks=[report])
            else:
                print(f"{ckpt} {name:18s} already has {n_trials} trials")

            trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            pd.DataFrame([{"trial": t.number, "roc_auc": t.value, **{k: t.user_attrs.get(k) for k in
                           ("pr_auc", "pr_lift", "brier", "fit_seconds")}, "params": json.dumps(t.params)}
                          for t in trials]).to_csv(os.path.join(out_dir, f"{tag}.csv"), index=False)
            b = study.best_trial
            write_json(os.path.join(out_dir, f"{tag}_best.json"),
                       {"model": name, "checkpoint": ckpt, "n_trials": len(trials), "trial": b.number,
                        "roc_auc": b.value, "pr_auc": b.user_attrs["pr_auc"], "params": b.params})
            print(f"{ckpt} {name:18s} BEST ROC {b.value:.4f} vs untuned {untuned['roc_auc']:.4f} "
                  f"(gain {b.value - untuned['roc_auc']:+.4f}): {b.params}")
            collect(out_dir, checkpoints(), pattern)

    summ = collect(out_dir, checkpoints(), pattern)
    if summ is not None:
        print("\n" + summ.drop(columns="best_params").to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
