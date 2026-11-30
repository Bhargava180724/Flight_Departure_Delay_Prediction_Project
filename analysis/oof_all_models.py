"""Out-of-fold predictions for ONE model and checkpoint (tuned parameters, seed 0, five folds).

    python analysis/oof_all_models.py --model adaboost --checkpoint T30

Writes results/analysis/oof_models/<checkpoint>_<model>.parquet (columns: fold, y, p), one file per job so several models
can be computed side by side. analysis/error_analysis_models.py merges them with the top-3 predictions that already exist.
Development data only.
"""
import argparse
import os

from common import Xy, cfg, fit_predict, load, out_dir, pd, rolling_folds, tuned_params

OUT = out_dir(os.path.join("analysis", "oof_models"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    a = ap.parse_args()
    seed = cfg()["analysis"]["seed"]
    path = os.path.join(OUT, f"{a.checkpoint}_{a.model}.parquet")
    if os.path.exists(path):
        print("exists, skipping", path)
        return
    d = load(a.checkpoint)
    X, y = Xy(d)
    frames = []
    for fold in rolling_folds(d):
        _, p, fit_s = fit_predict(a.model, X, y, fold, tuned_params(a.checkpoint).get(a.model, {}), seed=seed)
        frames.append(pd.DataFrame({"fold": fold.name, "y": y[fold.valid_idx], "p": p}))
        print(f"{a.checkpoint} {a.model} fold {fold.name}: {fit_s:.0f}s", flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(path)
    print("saved", path)


if __name__ == "__main__":
    main()
