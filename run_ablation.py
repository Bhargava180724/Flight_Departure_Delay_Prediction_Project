"""Analysis A: feature-group ablation with the best model, on the evaluation folds (development data only).

    python run_ablation.py                              # best tuned model, both checkpoints, seed 0
    python run_ablation.py --model xgboost --checkpoints T30 --seeds 0 1 2

Conditions: all features; drop one group at a time; each group alone. Groups come from
configs/modelling.json -> "feature_groups" (schedule, aircraft, airport_load, weather).
Output: results/ablation/ablation_<ckpt>.csv (one row per run, resumable), ablation_summary.csv/.md and
ablation_<ckpt>.png. The change in ROC-AUC / PR-AUC per group explains the T30 vs T360 gap.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))

from common import (Xy, checkpoints, fit_predict, load, out_dir, pd, plt, ranked_models, rolling_folds,  # noqa: E402
                    savefig, score, tuned_params)
from model.data import feature_groups, features  # noqa: E402

OUT = out_dir("ablation")


def conditions():
    groups = feature_groups()
    allf = features()
    conds = {"all": allf}
    for g, cols in groups.items():
        conds[f"drop_{g}"] = [c for c in allf if c not in cols]
    for g, cols in groups.items():
        conds[f"only_{g}"] = list(cols)
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="default: best model per checkpoint (tuned CV ranking)")
    ap.add_argument("--checkpoints", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="+", default=None)
    a = ap.parse_args()
    conds = conditions()
    summaries = []
    for ck in a.checkpoints or checkpoints():
        name = a.model or ranked_models(ck)[0]
        params = tuned_params(ck).get(name, {})
        path = os.path.join(OUT, f"ablation_{ck}.csv")
        done = pd.read_csv(path, dtype={"fold": str}) if os.path.exists(path) else pd.DataFrame()
        d = load(ck)
        X, y = Xy(d)
        print(f"\n=== {ck}: ablation with {name} ({len(params)} tuned params)")
        for fold in rolling_folds(d, only=a.folds):
            for cond, cols in conds.items():
                for seed in a.seeds:
                    if not done.empty and ((done.model == name) & (done.condition == cond) & (done.fold == fold.name)
                                           & (done.seed == seed)).any():
                        continue
                    _, p, fit_s = fit_predict(name, X, y, fold, params, seed=seed, cols=cols)
                    m = score(y[fold.valid_idx], p)
                    row = {"checkpoint": ck, "model": name, "condition": cond, "n_features": len(cols), "fold": fold.name,
                           "seed": seed, **m, "fit_seconds": round(fit_s, 1)}
                    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                    done.to_csv(path, index=False)
                    print(f"{ck} {name} {cond:22s} fold {fold.name:>2s} seed {seed}: ROC {m['roc_auc']:.4f} PR {m['pr_auc']:.4f} ({fit_s:.0f}s)")
        g = done[done.model == name].groupby("condition", sort=False)[["roc_auc", "pr_auc", "pr_lift"]].mean()
        g["roc_change_vs_all"] = g.roc_auc - g.loc["all", "roc_auc"]
        g["pr_change_vs_all"] = g.pr_auc - g.loc["all", "pr_auc"]
        g.insert(0, "model", name)
        g.insert(0, "checkpoint", ck)
        summaries.append(g.reset_index())

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["#4c78a8" if c == "all" else "#e45756" if c.startswith("drop") else "#54a24b" for c in g.index]
        ax.bar(g.index, g.roc_auc, color=colors)
        ax.set_ylim(max(0.5, g.roc_auc.min() - 0.03), g.roc_auc.max() + 0.01)
        ax.set_ylabel("ROC-AUC (mean over folds)")
        ax.set_title(f"Feature-group ablation, {name}, {ck}  (red = group dropped, green = group alone)")
        ax.tick_params(axis="x", rotation=40)
        savefig(fig, os.path.join(OUT, f"ablation_{ck}.png"))

    s = pd.concat(summaries, ignore_index=True)
    s.to_csv(os.path.join(OUT, "ablation_summary.csv"), index=False)
    cols = list(s.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in s.itertuples(index=False)]
    open(os.path.join(OUT, "ablation_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n" + s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
