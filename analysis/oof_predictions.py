"""Out-of-fold validation predictions of the top models (tuned parameters, seed 0) -> results/analysis/oof_<ckpt>.parquet.

    python analysis/oof_predictions.py [--top 3] [--checkpoints T30 T360]

One row per validation flight of every evaluation fold, with the model's probability, the label, and the columns the
threshold and error analyses need (airline, origin, hour, month). Development data only.
"""
import argparse
import os

from common import (Xy, cfg, checkpoints, fit_predict, load, out_dir, pd, ranked_models, rolling_folds, tuned_params)

OUT = out_dir("analysis")
META = ["AIRLINE", "ORIGIN_AIRPORT", "dep_hour", "MONTH", "dow"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=None, help="default: config analysis.top_models")
    ap.add_argument("--checkpoints", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    for ck in a.checkpoints or checkpoints():
        models = ranked_models(ck)[:a.top or cfg()["analysis"]["top_models"]]
        d = load(ck)
        X, y = Xy(d)
        frames = []
        for fold in rolling_folds(d):
            for name in models:
                _, p, fit_s = fit_predict(name, X, y, fold, tuned_params(ck).get(name, {}), seed=a.seed if a.seed is not None else cfg()["analysis"]["seed"])
                f = X.iloc[fold.valid_idx][META].copy()
                f.insert(0, "p", p)
                f.insert(0, "y", y[fold.valid_idx])
                f.insert(0, "fold", fold.name)
                f.insert(0, "model", name)
                frames.append(f)
                print(f"{ck} {name:18s} fold {fold.name:>2s}: {fit_s:.0f}s")
        pd.concat(frames, ignore_index=True).to_parquet(os.path.join(OUT, f"oof_{ck}.parquet"))
        print("saved", f"results/analysis/oof_{ck}.parquet", "models:", models)


if __name__ == "__main__":
    main()
