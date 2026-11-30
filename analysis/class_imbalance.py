"""Analysis H: class weights vs none (config analysis.imbalance_models), tuned parameters, evaluation folds.

    python analysis/class_imbalance.py [--checkpoints T30 T360]

class_weight="balanced" against the unweighted tuned model: effect on ROC-AUC, PR-AUC and calibration (Brier, ECE).
Output: results/analysis/imbalance_folds.csv, imbalance_summary.csv, imbalance.png. Development data only.
"""
import argparse
import os

from common import (Xy, cfg, checkpoints, ece, fit_predict, load, out_dir, pd, plt, rolling_folds, savefig, score, tuned_params)

OUT = out_dir("analysis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=None)
    a = ap.parse_args()
    ac = cfg()["analysis"]
    rows = []
    for ck in a.checkpoints or checkpoints():
        d = load(ck)
        X, y = Xy(d)
        for fold in rolling_folds(d):
            for name in ac["imbalance_models"]:
                for setting, extra in (("none", {}), ("balanced", {"class_weight": "balanced"})):
                    params = {**tuned_params(ck).get(name, {}), **extra}
                    _, p, fit_s = fit_predict(name, X, y, fold, params, seed=ac["seed"])
                    yv = y[fold.valid_idx]
                    m = score(yv, p)
                    rows.append({"checkpoint": ck, "model": name, "class_weight": setting, "fold": fold.name,
                                 "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "brier": m["brier"],
                                 "ece": ece(yv, p, ac["calibration_bins"]), "mean_predicted": float(p.mean()), "base_rate": m["base_rate"]})
                    print(f"{ck} {name:9s} {setting:9s} fold {fold.name:>2s}: ROC {m['roc_auc']:.4f} PR {m['pr_auc']:.4f} "
                          f"Brier {m['brier']:.4f} ({fit_s:.0f}s)")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "imbalance_folds.csv"), index=False)
    s = t.groupby(["checkpoint", "model", "class_weight"])[["roc_auc", "pr_auc", "brier", "ece", "mean_predicted", "base_rate"]].mean().reset_index()
    s.to_csv(os.path.join(OUT, "imbalance_summary.csv"), index=False)
    print("\n" + s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric in zip(axes, ("pr_auc", "brier", "ece")):
        piv = s.assign(key=s.checkpoint + " " + s.model).pivot(index="key", columns="class_weight", values=metric)
        piv.plot.bar(ax=ax)
        ax.set_title(metric)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
    savefig(fig, os.path.join(OUT, "imbalance.png"))


if __name__ == "__main__":
    main()
