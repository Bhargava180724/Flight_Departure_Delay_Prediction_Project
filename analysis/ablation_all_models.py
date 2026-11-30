"""Analysis A (feature-group ablation) for every model, and the report that compares them.

    python analysis/ablation_all_models.py --model adaboost --checkpoint T30     # one job
    python analysis/ablation_all_models.py --report                              # tables and charts from all jobs

One job trains one model under the 9 conditions (all features, drop each group, each group alone) on one evaluation
fold (config analysis.shap_fold, November, the largest training set), seed 0, tuned parameters. Writes
results/ablation_models/<checkpoint>_<model>.csv. The LightGBM rows are taken from the five-fold ablation already in
results/ablation/ (same fold, same seed). Development data only.
"""
import argparse
import os
import sys

from common import (ROOT, Xy, cfg, checkpoints, fit_predict, load, out_dir, np, pd, plt, rolling_folds, savefig, score, tuned_params)
sys.path.insert(0, ROOT)
from run_ablation import conditions  # noqa: E402

OUT = out_dir("ablation_models")
ORDER = ["logreg", "pca_logreg", "decision_tree", "adaboost", "random_forest", "gradient_boosting", "catboost", "xgboost", "lightgbm"]


def run_job(model, ck):
    ac = cfg()["analysis"]
    path = os.path.join(OUT, f"{ck}_{model}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    d = load(ck)
    X, y = Xy(d)
    fold = next(rolling_folds(d, only=[ac["shap_fold"]]))
    params = tuned_params(ck).get(model, {})
    for cond, cols in conditions().items():
        if not done.empty and (done.condition == cond).any():
            continue
        _, p, fit_s = fit_predict(model, X, y, fold, params, seed=ac["seed"], cols=cols)
        m = score(y[fold.valid_idx], p)
        done = pd.concat([done, pd.DataFrame([{"checkpoint": ck, "model": model, "condition": cond, "n_features": len(cols),
                                               "fold": fold.name, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                                               "fit_seconds": round(fit_s, 1)}])], ignore_index=True)
        done.to_csv(path, index=False)
        print(f"{ck} {model} {cond:20s} ROC {m['roc_auc']:.4f} ({fit_s:.0f}s)", flush=True)


def report():
    fold = cfg()["analysis"]["shap_fold"]
    frames = [pd.read_csv(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT)) if f.endswith(".csv") and f[0] == "T"]
    for ck in checkpoints():
        lg = os.path.join(os.path.dirname(OUT), "ablation", f"ablation_{ck}.csv")
        if os.path.exists(lg):
            a = pd.read_csv(lg, dtype={"fold": str})
            a = a[(a.model == "lightgbm") & (a.fold == fold) & (a.seed == cfg()["analysis"]["seed"])]
            frames.append(a[["checkpoint", "model", "condition", "n_features", "fold", "roc_auc", "pr_auc"]])
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(os.path.join(OUT, "ablation_all_models_long.csv"), index=False)
    conds = list(conditions())
    lines = []
    for ck in checkpoints():
        t = d[d.checkpoint == ck].pivot(index="model", columns="condition", values="roc_auc").reindex(columns=conds)
        t = t.loc[[m for m in ORDER if m in t.index]]
        change = t.sub(t["all"], axis=0).drop(columns="all")
        t.round(4).to_csv(os.path.join(OUT, f"ablation_roc_{ck}.csv"))
        change.round(4).to_csv(os.path.join(OUT, f"ablation_change_{ck}.csv"))
        lines.append(f"### {ck}: ROC-AUC with all features, and change when a group is removed or used alone (fold {fold})\n")
        hdr = ["model", "all features"] + [c.replace("_", " ") for c in conds[1:]]
        lines += ["| " + " | ".join(hdr) + " |", "| " + " | ".join("---" for _ in hdr) + " |"]
        for m in t.index:
            lines.append("| " + " | ".join([m, f"{t.loc[m, 'all']:.4f}"] + [f"{change.loc[m, c]:+.4f}" for c in conds[1:]]) + " |")
        lines.append("")
        fig, ax = plt.subplots(figsize=(11, 5))
        im = ax.imshow(change.values, aspect="auto", cmap="RdYlGn", vmin=-0.3, vmax=0.0)
        ax.set_xticks(range(len(change.columns)))
        ax.set_xticklabels([c.replace("_", "\n") for c in change.columns], fontsize=8)
        ax.set_yticks(range(len(change)))
        ax.set_yticklabels(change.index)
        for i in range(change.shape[0]):
            for j in range(change.shape[1]):
                ax.text(j, i, f"{change.values[i, j]:+.3f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, label="change in ROC-AUC against the full model")
        ax.set_title(f"Feature-group ablation across models ({ck}, fold {fold}; left four = group removed, right four = group alone)")
        savefig(fig, os.path.join(OUT, f"fig_ablation_models_{ck}.png"))
    open(os.path.join(OUT, "ablation_all_models.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--checkpoint")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run_job(a.model, a.checkpoint)


if __name__ == "__main__":
    main()
