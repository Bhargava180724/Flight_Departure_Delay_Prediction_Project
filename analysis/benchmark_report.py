"""Step 4 report: everything the benchmark section needs, from results/cv (tuned runs) -> results/benchmark/.

    python analysis/benchmark_report.py [--variant tuned]

  benchmark_table.csv / .md     model x checkpoint: ROC-AUC, PR-AUC, PR-lift, Brier, fit time (mean ± std)
  roc_by_fold_<ckpt>.png        per-fold ROC-AUC, one line per model (the month effect)
  paired_comparison.csv         best vs runner-up: difference per fold and Wilcoxon signed-rank over fold-seed pairs
  pca_vs_nopca.csv / .md        pca_logreg vs logreg, with components kept and explained variance
  tuning_gain.csv / .md         tuned minus default (seed 0 runs, same folds) per model and checkpoint
"""
import argparse
import os

from scipy.stats import wilcoxon

from common import (ROOT, Xy, checkpoints, cv_results, fit_predict, load, np, out_dir, pd, plt, rolling_folds,
                    savefig, tuned_params)

OUT = out_dir("benchmark")
METRICS = ["roc_auc", "pr_auc", "pr_lift", "brier", "fit_seconds"]


def md(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    rows = [[floatfmt.format(v) if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False)]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def pm(s, nd=4):
    return f"{s.mean():.{nd}f} ± {s.std():.{nd}f}"


def benchmark_table(r):
    rows = []
    for (ck, m), g in r.groupby(["checkpoint", "model"]):
        rows.append({"checkpoint": ck, "model": m, "runs": len(g), "roc_auc": pm(g.roc_auc), "pr_auc": pm(g.pr_auc),
                     "pr_lift": pm(g.pr_lift, 2), "brier": pm(g.brier), "fit_seconds": pm(g.fit_seconds, 1),
                     "_sort": g.roc_auc.mean()})
    t = pd.DataFrame(rows).sort_values(["checkpoint", "_sort"], ascending=[True, False]).drop(columns="_sort")
    t.to_csv(os.path.join(OUT, "benchmark_table.csv"), index=False)
    open(os.path.join(OUT, "benchmark_table.md"), "w", encoding="utf-8").write(md(t))
    print(t.to_string(index=False))


def fold_chart(r):
    for ck, g in r.groupby("checkpoint"):
        fig, ax = plt.subplots(figsize=(9, 5))
        order = g.groupby("model").roc_auc.mean().sort_values(ascending=False).index
        for m in order:
            p = g[g.model == m].groupby("fold", sort=False).roc_auc.mean()
            p = p.reindex(sorted(p.index, key=int))
            ax.plot(["Jul", "Aug", "Sep", "Oct", "Nov"][:len(p)] if len(p) == 5 else p.index, p.values, marker="o", label=m)
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"ROC-AUC by validation month ({ck})")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
        savefig(fig, os.path.join(OUT, f"roc_by_fold_{ck}.png"))


def paired(r):
    rows = []
    for ck, g in r.groupby("checkpoint"):
        full = g.groupby("model").filter(lambda x: len(x) >= 15)
        order = full.groupby("model").roc_auc.mean().sort_values(ascending=False).index
        if len(order) < 2:
            continue
        a, b = order[0], order[1]
        pa = full[full.model == a].set_index(["fold", "seed"]).roc_auc
        pb = full[full.model == b].set_index(["fold", "seed"]).roc_auc
        diff = (pa - pb.reindex(pa.index)).dropna()
        stat = wilcoxon(diff) if (diff != 0).any() else None
        per_fold = diff.groupby(level="fold").mean()
        rows.append({"checkpoint": ck, "best": a, "runner_up": b, "pairs": len(diff), "mean_diff_roc": diff.mean(),
                     "wins": int((diff > 0).sum()), "wilcoxon_p": None if stat is None else stat.pvalue,
                     **{f"diff_fold_{k}": v for k, v in per_fold.items()}})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "paired_comparison.csv"), index=False)
    print("\n" + t.to_string(index=False))


def pca_vs_nopca(variant):
    rows = []
    for ck in checkpoints():
        d = load(ck)
        X, y = Xy(d)
        for fold in rolling_folds(d):
            for name in ("logreg", "pca_logreg"):
                params = tuned_params(ck).get(name, {}) if variant == "tuned" else {}
                pipe, p, _ = fit_predict(name, X, y, fold, params, seed=0)
                from model.metrics import score
                s = score(y[fold.valid_idx], p)
                row = {"checkpoint": ck, "model": name, "fold": fold.name, "roc_auc": s["roc_auc"], "pr_auc": s["pr_auc"]}
                if name == "pca_logreg":
                    pca = pipe.named_steps["pca"]
                    row.update(n_components=int(pca.n_components_), explained_variance=float(pca.explained_variance_ratio_.sum()),
                               input_dims=int(pca.n_features_in_))
                rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "pca_vs_nopca_folds.csv"), index=False)
    s = t.groupby(["checkpoint", "model"]).agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
                                               n_components=("n_components", "mean"),
                                               explained_variance=("explained_variance", "mean"),
                                               input_dims=("input_dims", "mean")).reset_index()
    s.to_csv(os.path.join(OUT, "pca_vs_nopca.csv"), index=False)
    open(os.path.join(OUT, "pca_vs_nopca.md"), "w", encoding="utf-8").write(md(s))
    print("\n" + s.to_string(index=False))


def tuning_gain(tuned, default):
    """Seed 0 only: every model has default seed-0 runs, so the comparison uses the same folds and seed."""
    t = tuned[tuned.seed == 0].groupby(["checkpoint", "model"])[["roc_auc", "pr_auc"]].mean()
    d = default[default.seed == 0].groupby(["checkpoint", "model"])[["roc_auc", "pr_auc"]].mean()
    j = t.join(d, lsuffix="_tuned", rsuffix="_default").dropna()
    j["roc_gain"] = j.roc_auc_tuned - j.roc_auc_default
    j["pr_gain"] = j.pr_auc_tuned - j.pr_auc_default
    j = j.reset_index().sort_values(["checkpoint", "roc_gain"], ascending=[True, False])
    j.to_csv(os.path.join(OUT, "tuning_gain.csv"), index=False)
    open(os.path.join(OUT, "tuning_gain.md"), "w", encoding="utf-8").write(md(j))
    print("\n" + j.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="tuned")
    ap.add_argument("--skip-pca", action="store_true", help="skip the (re-fitting) PCA comparison")
    a = ap.parse_args()
    r = cv_results(a.variant)
    if r.empty:
        raise SystemExit(f"no results for variant {a.variant!r} in results/cv")
    benchmark_table(r)
    fold_chart(r)
    paired(r)
    tuning_gain(r, cv_results("default"))
    if not a.skip_pca:
        pca_vs_nopca(a.variant)
    print("done ->", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
