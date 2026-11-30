"""Analysis G: where does the best model fail? ROC-AUC and LATE rate by airline, origin airport and hour of day.

    python analysis/error_analysis.py   # needs analysis/oof_predictions.py first

Output: results/analysis/error_by_<column>_<ckpt>.csv and error_analysis_<ckpt>.png.
"""
import os

from sklearn.metrics import roc_auc_score

from common import checkpoints, np, out_dir, pd, plt, ranked_models, savefig

OUT = out_dir("analysis")


def by(o, col, min_n=2000):
    rows = []
    for v, g in o.groupby(col):
        ok = len(g) >= min_n and g.y.nunique() == 2
        rows.append({col: v, "flights": len(g), "late_rate": g.y.mean(), "mean_predicted": g.p.mean(),
                     "roc_auc": roc_auc_score(g.y, g.p) if ok else np.nan})
    return pd.DataFrame(rows)


def main():
    for ck in checkpoints():
        path = os.path.join(OUT, f"oof_{ck}.parquet")
        if not os.path.exists(path):
            print("skip", ck, "- run analysis/oof_predictions.py first")
            continue
        best = ranked_models(ck)[0]
        o = pd.read_parquet(path)
        o = o[o.model == best]
        fig, axes = plt.subplots(3, 1, figsize=(13, 12))
        for ax, col in zip(axes, ["AIRLINE", "ORIGIN_AIRPORT", "dep_hour"]):
            t = by(o, col)
            t.to_csv(os.path.join(OUT, f"error_by_{col}_{ck}.csv"), index=False)
            t = t.sort_values("roc_auc") if col != "dep_hour" else t
            ax.bar(t[col].astype(str), t.roc_auc, color="#4c78a8", label="ROC-AUC")
            ax.set_ylim(0.5, max(0.9, t.roc_auc.max() + 0.02))
            ax.set_ylabel("ROC-AUC")
            ax2 = ax.twinx()
            ax2.plot(t[col].astype(str), t.late_rate, color="#e45756", marker="o", label="LATE rate")
            ax2.set_ylabel("LATE rate")
            ax.set_title(f"{best} ({ck}): ROC-AUC (bars) and LATE rate (line) by {col}")
            ax.tick_params(axis="x", rotation=90, labelsize=8)
        savefig(fig, os.path.join(OUT, f"error_analysis_{ck}.png"))
        print(ck, best, "done")


if __name__ == "__main__":
    main()
