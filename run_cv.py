"""Rolling-fold cross-validation: model x checkpoint x fold x seed.

    python run_cv.py --models majority logreg                     # all checkpoints, folds and seeds
    python run_cv.py --models lightgbm --checkpoints T30 --seeds 0
    python run_cv.py --models xgboost --params configs/best_params.json
    python run_cv.py --models logreg --folds 11 --train-subsample 200000   # quick smoke test

Defaults (checkpoints, folds, seeds, subsample sizes, output folder) come from the frozen
files and configs/modelling.json; the options below only override them.

Results are appended to <output_dir>/cv_<checkpoint>.csv, one row per (model, fold, seed).
Finished runs are skipped, so the script can be stopped and restarted (use --overwrite to redo).
A summary with mean ± std is written to <output_dir>/summary.csv.

Never touches the test period: data.load() returns development rows only.
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="default: all configured models")
    ap.add_argument("--checkpoints", nargs="+", default=None, help="default: all in feature_spec.json")
    ap.add_argument("--folds", nargs="+", default=None, help="fold names, default: all in split_manifest.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: config 'seeds'")
    ap.add_argument("--train-subsample", type=int, default=None,
                    help="rows per training fold for ALL models (default: each model's config value)")
    ap.add_argument("--params", default=None, help="JSON file {model: {param: value}} with tuned params")
    ap.add_argument("--data-dir", default=None, help="folder with the frozen files (default: repo root)")
    ap.add_argument("--config", default=None, help="config file (default: configs/modelling.json)")
    ap.add_argument("--variant", default=None,
                    help="label for this set of settings (default: built from --params and --train-subsample)")
    ap.add_argument("--overwrite", action="store_true", help="redo runs of the SAME variant")
    return ap.parse_args()


DEFAULT_VARIANT = "default"


def variant_name(params_path=None, train_subsample=None):
    """Label that separates runs made with different settings.

    No --params and no --train-subsample -> "default" (each model's config values).
    Otherwise the params file name and/or "sub<rows>", e.g. "best_params", "default_sub200000".
    """
    parts = [os.path.splitext(os.path.basename(params_path))[0] if params_path else DEFAULT_VARIANT]
    if train_subsample:
        parts.append(f"sub{train_subsample}")
    return "_".join(parts)


def main():
    a = parse_args()
    # every helper reads these, so set them before importing the model package
    if a.data_dir:
        os.environ["FDDP_DATA"] = os.path.abspath(a.data_dir)
    if a.config:
        os.environ["FDDP_CONFIG"] = os.path.abspath(a.config)

    from model.config import cfg
    from model.data import Xy, checkpoints, load
    from model.folds import rolling_folds, subsample
    from model.metrics import score, summarize
    from model.models import MODELS, build, train_subsample, uses_seed

    models = a.models or MODELS
    unknown = set(models) - set(MODELS)
    if unknown:
        sys.exit(f"unknown models {sorted(unknown)}; choose from {MODELS}")
    ckpts = a.checkpoints or checkpoints()
    seeds = a.seeds or cfg()["seeds"]
    out = cfg()["output_dir"]
    os.makedirs(out, exist_ok=True)
    tuned = json.load(open(a.params)) if a.params else {}
    variant = a.variant or variant_name(a.params, a.train_subsample)
    print(f"variant: {variant}")

    for ckpt in ckpts:
        path = os.path.join(out, f"cv_{ckpt}.csv")
        done = read_results(path)
        d = load(ckpt)
        X, y = Xy(d)
        print(f"\n=== {ckpt}: {len(d):,} development flights, LATE rate {y.mean():.4f}")

        for fold in rolling_folds(d, only=a.folds):
            for name in models:
                for seed in (seeds if uses_seed(name) else seeds[:1]):
                    same = (done.model == name) & (done.fold == fold.name) & \
                           (done.seed == seed) & (done.variant == variant) if not done.empty else None
                    is_done = same is not None and same.any()
                    if is_done and not a.overwrite:
                        print(f"skip {ckpt} {name} fold {fold.name} seed {seed} [{variant}] (already in {path})")
                        continue
                    n_sub = a.train_subsample or train_subsample(name)
                    tr = subsample(fold.train_idx, n_sub, seed)
                    params = tuned.get(name, {})
                    pipe = build(name, seed=seed, params=params)

                    t0 = time.time()
                    pipe.fit(X.iloc[tr], y[tr])
                    fit_s = time.time() - t0
                    p = pipe.predict_proba(X.iloc[fold.valid_idx])[:, 1]
                    m = score(y[fold.valid_idx], p)

                    row = {"checkpoint": ckpt, "model": name, "variant": variant, "fold": fold.name, "seed": seed,
                           "train_end": str(fold.train_end), "valid_start": str(fold.valid_start),
                           "n_train": len(tr), "n_valid": len(fold.valid_idx), **m,
                           "fit_seconds": round(fit_s, 1), "params": json.dumps(params)}
                    print(f"{ckpt} {name:18s} [{variant}] fold {fold.name:>2s} seed {seed}: "
                          f"ROC {m['roc_auc']:.4f}  PR {m['pr_auc']:.4f}  lift {m['pr_lift']:.2f}  "
                          f"({len(tr):,} train rows, {fit_s:.0f}s)")
                    if is_done:                                    # --overwrite: replace only this variant's row
                        done = done[~same]
                    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                    done.to_csv(path, index=False)                 # save after every run

    files = [os.path.join(out, f"cv_{c}.csv") for c in checkpoints() if os.path.exists(os.path.join(out, f"cv_{c}.csv"))]
    allres = pd.concat([read_results(f) for f in files], ignore_index=True)
    summ = summarize(allres)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False, encoding="utf-8")
    print("\n" + summ[["checkpoint", "model", "variant", "roc_auc", "pr_auc", "pr_lift", "runs"]]
          .to_string(index=False).replace("±", "+/-"))


def read_results(path):
    """Results file, or an empty frame. Rows written before the 'variant' column existed
    were all made with config defaults and all rows, so they are labelled "default"."""
    if not os.path.exists(path):
        return pd.DataFrame()
    d = pd.read_csv(path, dtype={"fold": str})
    if "variant" not in d.columns:
        d.insert(2, "variant", DEFAULT_VARIANT)
    d["variant"] = d["variant"].fillna(DEFAULT_VARIANT)
    return d


if __name__ == "__main__":
    main()
