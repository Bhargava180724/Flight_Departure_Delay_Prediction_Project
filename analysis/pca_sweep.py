"""Analysis F: PCA sweep. pca_logreg at several explained-variance levels (config analysis.pca_variances).

    python analysis/pca_sweep.py [--skip-run]

Runs run_cv.py with --params and --variant pca_var<level> (seed 0, 5 folds, both checkpoints), keeping the tuned C when
there is one. Then reads the results and counts how many components each level keeps (one fit per checkpoint).
Output: results/analysis/pca_sweep.csv, pca_sweep.png.
"""
import argparse
import json
import os
import subprocess
import sys

from common import (ROOT, Xy, cfg, checkpoints, cv_results, fit_predict, load, np, out_dir, pd, plt, rolling_folds, savefig,
                    tuned_params)

OUT = out_dir("analysis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-run", action="store_true", help="only read results that already exist")
    a = ap.parse_args()
    ac = cfg()["analysis"]
    rows = []
    for v in ac["pca_variances"]:
        variant = f"pca_var{v:.2f}"
        if not a.skip_run:
            for ck in checkpoints():
                c = tuned_params(ck).get("pca_logreg", {}).get("C", cfg()["models"]["pca_logreg"]["params"]["C"])
                pfile = os.path.join(OUT, f"pca_params_{ck}_{v:.2f}.json")
                json.dump({"pca_logreg": {"pca__n_components": v, "C": c}}, open(pfile, "w"))
                subprocess.run([sys.executable, os.path.join(ROOT, "run_cv.py"), "--models", "pca_logreg", "--checkpoints", ck,
                                "--seeds", str(ac["seed"]), "--params", pfile, "--variant", variant], cwd=ROOT, check=True)
        r = cv_results(variant)
        for ck, g in r.groupby("checkpoint"):
            rows.append({"checkpoint": ck, "variance": v, "roc_auc": g.roc_auc.mean(), "pr_auc": g.pr_auc.mean(), "runs": len(g)})
    t = pd.DataFrame(rows)
    comps = []
    for ck in checkpoints():
        d = load(ck)
        X, y = Xy(d)
        fold = next(rolling_folds(d, only=[cfg()["analysis"]["shap_fold"]]))
        for v in ac["pca_variances"]:
            pipe, _, _ = fit_predict("pca_logreg", X, y, fold, {"pca__n_components": v}, seed=ac["seed"])
            comps.append({"checkpoint": ck, "variance": v, "n_components": int(pipe.named_steps["pca"].n_components_),
                          "input_dims": int(pipe.named_steps["pca"].n_features_in_)})
    t = t.merge(pd.DataFrame(comps), on=["checkpoint", "variance"], how="left")
    t.to_csv(os.path.join(OUT, "pca_sweep.csv"), index=False)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for ck, g in t.groupby("checkpoint"):
        ax.plot(g.n_components, g.roc_auc, marker="o", label=ck)
        for _, r in g.iterrows():
            ax.annotate(f"{r.variance:.0%}", (r.n_components, r.roc_auc), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("PCA components kept")
    ax.set_ylabel("ROC-AUC (mean over folds)")
    ax.set_title("pca_logreg: components vs ROC-AUC (labels = explained variance)")
    ax.legend()
    savefig(fig, os.path.join(OUT, "pca_sweep.png"))


if __name__ == "__main__":
    main()
