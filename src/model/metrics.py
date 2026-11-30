"""Metrics required by the brief (ROC-AUC, PR-AUC) plus a few that help reading them.

pr_lift = PR-AUC / base rate. A random or constant model scores ~1.0, so it makes
PR-AUC comparable across folds whose LATE rate differs (13% in Oct vs 25% in Jun).
"""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def score(y, p):
    base = float(np.mean(y))
    pr = float(average_precision_score(y, p))
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": pr,
            "base_rate": base,
            "pr_lift": pr / base,
            "brier": float(brier_score_loss(y, p))}


METRICS = ["roc_auc", "pr_auc", "pr_lift", "brier"]


def summarize(results, by=("checkpoint", "model", "variant"), metrics=METRICS):
    """Mean, std and 'mean ± std' text per model and variant, over all folds and seeds.
    Runs with different settings (variants) are never averaged together."""
    by = [c for c in by if c in results.columns]
    g = results.groupby(by)
    out = g[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    for m in metrics:
        out[m] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(out[f"{m}_mean"], out[f"{m}_std"].fillna(0))]
    out["runs"] = g.size()
    return out.reset_index().sort_values(["checkpoint", "roc_auc_mean"], ascending=[True, False])
