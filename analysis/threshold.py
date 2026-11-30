"""Analysis D: decision threshold -> results/analysis/threshold_<ckpt>.csv, operating_points.csv, threshold_<ckpt>.png.

    python analysis/threshold.py        # needs analysis/oof_predictions.py first

Best tuned model, out-of-fold validation predictions pooled over the 5 evaluation folds. Precision, recall and F1 across
thresholds; operating points: max-F1 threshold, flag the top 5% and top 10% of flights (computed per fold, then averaged).
"""
import os

from sklearn.metrics import precision_recall_curve

from common import ROOT, checkpoints, np, out_dir, pd, plt, ranked_models, savefig

OUT = out_dir("analysis")


def prf(y, flag):
    tp = int((flag & (y == 1)).sum())
    prec = tp / max(int(flag.sum()), 1)
    rec = tp / max(int((y == 1).sum()), 1)
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def main():
    points = []
    for ck in checkpoints():
        path = os.path.join(OUT, f"oof_{ck}.parquet")
        if not os.path.exists(path):
            print("skip", ck, "- run analysis/oof_predictions.py first")
            continue
        o = pd.read_parquet(path)
        best = ranked_models(ck)[0]
        o = o[o.model == best]
        y, p = o.y.to_numpy(), o.p.to_numpy()
        base = y.mean()
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
        sweep = pd.DataFrame([{"threshold": t, **dict(zip(("precision", "recall", "f1"), prf(y, p >= t))),
                               "flagged_share": float((p >= t).mean())} for t in grid])
        sweep.to_csv(os.path.join(OUT, f"threshold_{ck}.csv"), index=False)

        t_f1 = float(grid[sweep.f1.idxmax()])
        pr, rc, f1 = prf(y, p >= t_f1)
        pts = [{"checkpoint": ck, "model": best, "operating_point": f"max F1 (threshold {t_f1:.2f})", "threshold": t_f1,
                "precision": pr, "recall": rc, "f1": f1, "flagged_share": float((p >= t_f1).mean())}]
        for share in (0.05, 0.10):
            rows = []
            for _, g in o.groupby("fold"):
                gy, gp = g.y.to_numpy(), g.p.to_numpy()
                cut = np.quantile(gp, 1 - share)
                rows.append((*prf(gy, gp >= cut), cut))
            m = np.mean(rows, axis=0)
            pts.append({"checkpoint": ck, "model": best, "operating_point": f"top {share:.0%} of flights", "threshold": m[3],
                        "precision": m[0], "recall": m[1], "f1": m[2], "flagged_share": share})
        points += pts

        pcurve, rcurve, _ = precision_recall_curve(y, p)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].plot(rcurve, pcurve, color="#4c78a8", label=f"{best}")
        axes[0].axhline(base, color="grey", ls="--", lw=1, label=f"base rate {base:.3f}")
        for pt in pts:
            axes[0].scatter(pt["recall"], pt["precision"], s=60, zorder=3, label=pt["operating_point"])
        axes[0].set_xlabel("recall")
        axes[0].set_ylabel("precision")
        axes[0].set_title(f"Precision-recall curve ({ck}, pooled validation folds)")
        axes[0].legend(fontsize=8)
        for c in ("precision", "recall", "f1"):
            axes[1].plot(sweep.threshold, sweep[c], label=c)
        axes[1].axvline(t_f1, color="grey", ls="--", lw=1)
        axes[1].set_xlabel("threshold")
        axes[1].set_title("Precision / recall / F1 vs threshold")
        axes[1].legend()
        savefig(fig, os.path.join(OUT, f"threshold_{ck}.png"))

    t = pd.DataFrame(points)
    t.to_csv(os.path.join(OUT, "operating_points.csv"), index=False)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
