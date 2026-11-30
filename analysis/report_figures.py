"""Charts for the written report -> results/report/.

    python analysis/report_figures.py

fig_models_<ckpt>.png           ROC-AUC and PR-AUC of every tuned model (mean ± std over folds and seeds)
fig_tuned_vs_untuned_<ckpt>.png same model before and after tuning (seed 0, same folds)
fig_cv_vs_test.png              tuned CV ROC-AUC against the final test ROC-AUC per model
fig_checkpoints.png             T-30 against T-6 h for every model (tuned CV)
Reads results only; never touches the test rows (the test numbers come from results/final/test_<ckpt>.csv).
"""
import os

from common import ROOT, checkpoints, cv_results, np, out_dir, pd, plt, savefig

OUT = out_dir("report")
ORDER = ["majority", "logreg", "pca_logreg", "decision_tree", "adaboost", "random_forest", "gradient_boosting",
         "catboost", "xgboost", "lightgbm"]
COL = {"default": "#9ecae1", "tuned": "#08519c"}


def main():
    tuned, default = cv_results("tuned"), cv_results("default")
    for ck in checkpoints():
        t = tuned[tuned.checkpoint == ck]
        order = [m for m in ORDER if m in set(t.model)]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, metric, label in zip(axes, ("roc_auc", "pr_auc"), ("ROC-AUC", "PR-AUC")):
            g = t.groupby("model")[metric].agg(["mean", "std"]).loc[order]
            ax.barh(order, g["mean"], xerr=g["std"], color="#3182bd", capsize=3)
            for i, (m, s) in enumerate(zip(g["mean"], g["std"])):
                ax.text(m + s + 0.005, i, f"{m:.3f}", va="center", fontsize=8)
            ax.set_xlim(0 if metric == "pr_auc" else 0.45, g["mean"].max() + g["std"].max() + 0.08)
            ax.set_xlabel(f"{label} (mean ± std over 5 folds × 3 seeds)")
            ax.set_title(f"{label}, {ck}")
        savefig(fig, os.path.join(OUT, f"fig_models_{ck}.png"))

        a = t[t.seed == 0].groupby("model").roc_auc.mean()
        b = default[(default.checkpoint == ck) & (default.seed == 0)].groupby("model").roc_auc.mean()
        order2 = [m for m in order if m != "majority"]
        x = np.arange(len(order2))
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - 0.2, b.loc[order2], 0.4, label="untuned (default settings)", color=COL["default"])
        ax.bar(x + 0.2, a.loc[order2], 0.4, label="tuned (June fold, 40 trials)", color=COL["tuned"])
        for i, m in enumerate(order2):
            ax.text(i + 0.2, a[m] + 0.001, f"{a[m] - b[m]:+.4f}", ha="center", fontsize=7)
        lo = min(a.loc[order2].min(), b.loc[order2].min())
        ax.set_ylim(lo - 0.02, max(a.max(), b.max()) + 0.01)
        ax.set_xticks(x)
        ax.set_xticklabels(order2, rotation=30)
        ax.set_ylabel("ROC-AUC (mean over the 5 folds, seed 0)")
        ax.set_title(f"Same model before and after tuning ({ck}); numbers above the bars are the change")
        ax.legend()
        savefig(fig, os.path.join(OUT, f"fig_tuned_vs_untuned_{ck}.png"))

    test = {ck: pd.read_csv(os.path.join(ROOT, "results", "final", f"test_{ck}.csv")) for ck in checkpoints()}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, ck in zip(axes, checkpoints()):
        te = test[ck].set_index("model").loc[[m for m in ORDER if m != "majority"]]
        cvm = tuned[tuned.checkpoint == ck].groupby("model").roc_auc.mean()
        x = np.arange(len(te))
        ax.bar(x - 0.2, cvm.loc[te.index], 0.4, label="cross-validation (Jul-Nov)", color="#9ecae1")
        ax.bar(x + 0.2, te.roc_auc, 0.4, yerr=[te.roc_auc - te.roc_auc_ci_low, te.roc_auc_ci_high - te.roc_auc],
               capsize=2, label="final test (Dec 8-31), 95% CI", color="#08519c")
        ax.set_ylim(min(cvm.loc[te.index].min(), te.roc_auc.min()) - 0.03, te.roc_auc.max() + 0.02)
        ax.set_xticks(x)
        ax.set_xticklabels(te.index, rotation=35, ha="right")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(ck)
        ax.legend(fontsize=8)
    savefig(fig, os.path.join(OUT, "fig_cv_vs_test.png"))

    fig, ax = plt.subplots(figsize=(8, 5))
    m30 = tuned[tuned.checkpoint == "T30"].groupby("model").roc_auc.mean()
    m360 = tuned[tuned.checkpoint == "T360"].groupby("model").roc_auc.mean()
    for m in [m for m in ORDER if m != "majority"]:
        ax.plot(["T-30 min", "T-6 h"], [m30[m], m360[m]], marker="o", label=m)
    ax.set_ylabel("ROC-AUC (tuned CV)")
    ax.set_title("Predicting 6 hours ahead is much harder than 30 minutes ahead")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    savefig(fig, os.path.join(OUT, "fig_checkpoints.png"))


if __name__ == "__main__":
    main()
