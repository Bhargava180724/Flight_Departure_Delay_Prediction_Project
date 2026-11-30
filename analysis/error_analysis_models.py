"""Analysis E: error analysis across ALL models -> results/error_analysis/.

    python analysis/error_analysis_models.py [--checkpoints T30 T360]

Needs out-of-fold predictions for every model: the top-3 file results/analysis/oof_<ckpt>.parquet plus one file per other
model in results/analysis/oof_models/ (analysis/oof_all_models.py). Development data only. The majority baseline is left
out because it predicts the same value for every flight and so makes no flight-specific errors.

For each checkpoint it writes:
  error_rates_<ckpt>.csv/.png      each model at its own best-F1 threshold: precision, recall, false positives / negatives
  segment_auc_<ckpt>.csv/.png      ROC-AUC per model inside hour of day, previous-leg status, distance and the biggest airlines and airports
  segment_errors_<ckpt>.csv        missed-late and false-alarm rates per model and segment
  error_overlap_<ckpt>.csv/.png    how much the models' mistakes overlap (Jaccard) and how many flights every model gets wrong
  hard_flights_<ckpt>.csv/.png     profile of the flights that all models misjudge compared with all flights
"""
import argparse
import itertools
import os

from sklearn.metrics import roc_auc_score

from common import Xy, checkpoints, load, np, out_dir, pd, plt, rolling_folds, savefig

OUT = out_dir("error_analysis")
ORDER = ["logreg", "pca_logreg", "decision_tree", "adaboost", "random_forest", "gradient_boosting", "catboost", "xgboost", "lightgbm"]
META = ["dep_hour", "AIRLINE", "ORIGIN_AIRPORT", "prev_landed_by_T", "DISTANCE"]
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def meta_frame(ck):
    d = load(ck)
    X, y = Xy(d)
    parts = []
    for fold in rolling_folds(d):
        m = X.iloc[fold.valid_idx][META].reset_index(drop=True)
        m.insert(0, "y", y[fold.valid_idx])
        m.insert(0, "fold", fold.name)
        parts.append(m)
    m = pd.concat(parts, ignore_index=True)
    m["hour_band"] = pd.cut(m.dep_hour, [-1, 6, 11, 16, 21, 24], labels=["00-06", "07-11", "12-16", "17-21", "22-24"])
    m["previous_leg"] = np.where(m.prev_landed_by_T == 1, "landed by T", "not landed by T")
    m["distance_band"] = pd.qcut(m.DISTANCE, 3, labels=["short", "medium", "long"])
    return m


def load_predictions(ck, n):
    preds = {}
    top = os.path.join(out_dir("analysis"), f"oof_{ck}.parquet")
    if os.path.exists(top):
        o = pd.read_parquet(top)
        for m, g in o.groupby("model"):
            preds[m] = g[["fold", "y", "p"]].reset_index(drop=True)
    folder = os.path.join(out_dir("analysis"), "oof_models")
    for m in ORDER:
        f = os.path.join(folder, f"{ck}_{m}.parquet")
        if m not in preds and os.path.exists(f):
            preds[m] = pd.read_parquet(f)
    return {m: preds[m] for m in ORDER if m in preds and len(preds[m]) == n}


def best_threshold(y, p):
    best = (0, 0.5)
    for t in GRID:
        flag = p >= t
        tp = (flag & (y == 1)).sum()
        pr, rc = tp / max(flag.sum(), 1), tp / max((y == 1).sum(), 1)
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
        if f1 > best[0]:
            best = (f1, t)
    return best[1]


def seg_auc(g, p, min_n=2000):
    return roc_auc_score(g.y, p) if len(g) >= min_n and g.y.nunique() == 2 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=None)
    a = ap.parse_args()
    for ck in a.checkpoints or checkpoints():
        meta = meta_frame(ck)
        preds = load_predictions(ck, len(meta))
        if len(preds) < 2:
            print("not enough predictions for", ck)
            continue
        for m, df in preds.items():
            assert (df.y.to_numpy() == meta.y.to_numpy()).all() and (df.fold.astype(str).to_numpy() == meta.fold.astype(str).to_numpy()).all(), m
        y = meta.y.to_numpy()
        models = list(preds)
        wrong, rows = {}, []
        for m in models:
            p = preds[m].p.to_numpy()
            t = best_threshold(y, p)
            flag = p >= t
            fp, fn = int((flag & (y == 0)).sum()), int((~flag & (y == 1)).sum())
            tp = int((flag & (y == 1)).sum())
            wrong[m] = flag != (y == 1)
            rows.append({"model": m, "threshold": t, "precision": tp / max(flag.sum(), 1), "recall": tp / (y == 1).sum(),
                         "f1": 2 * tp / (flag.sum() + (y == 1).sum()), "false_alarms": fp, "missed_late": fn,
                         "false_alarm_rate": fp / (y == 0).sum(), "missed_late_rate": fn / (y == 1).sum(),
                         "error_rate": (fp + fn) / len(y)})
        er = pd.DataFrame(rows)
        er.to_csv(os.path.join(OUT, f"error_rates_{ck}.csv"), index=False)
        print(f"\n=== {ck}\n" + er.round(4).to_string(index=False))
        x = np.arange(len(er))
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        axes[0].bar(x - 0.2, er.false_alarm_rate, 0.4, label="false alarm rate (on-time flights flagged late)", color="#e6550d")
        axes[0].bar(x + 0.2, er.missed_late_rate, 0.4, label="missed-late rate (late flights not flagged)", color="#3182bd")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(er.model, rotation=35, ha="right")
        axes[0].set_title(f"Error types at each model's best-F1 threshold ({ck})")
        axes[0].legend(fontsize=8)
        axes[1].bar(er.model, er.error_rate, color="#756bb1")
        axes[1].set_title("Share of all flights misclassified")
        axes[1].tick_params(axis="x", rotation=35)
        savefig(fig, os.path.join(OUT, f"error_rates_{ck}.png"))

        top_air = meta.AIRLINE.value_counts().head(6).index
        top_org = meta.ORIGIN_AIRPORT.value_counts().head(6).index
        segs = [("hour_band", v) for v in meta.hour_band.cat.categories] + [("previous_leg", v) for v in ("landed by T", "not landed by T")] + \
               [("distance_band", v) for v in meta.distance_band.cat.categories] + [("AIRLINE", v) for v in top_air] + [("ORIGIN_AIRPORT", v) for v in top_org]
        auc_rows, err_rows = [], []
        for col, v in segs:
            mask = (meta[col] == v).to_numpy()
            for m in models:
                p = preds[m].p.to_numpy()
                g = meta[mask]
                auc_rows.append({"segment": f"{col}={v}", "model": m, "flights": int(mask.sum()), "roc_auc": seg_auc(g, p[mask])})
                t = er.set_index("model").threshold[m]
                flag = p[mask] >= t
                yy = y[mask]
                err_rows.append({"segment": f"{col}={v}", "model": m, "flights": int(mask.sum()), "late_rate": yy.mean(),
                                 "missed_late_rate": ((~flag) & (yy == 1)).sum() / max((yy == 1).sum(), 1),
                                 "false_alarm_rate": (flag & (yy == 0)).sum() / max((yy == 0).sum(), 1)})
        sa = pd.DataFrame(auc_rows)
        sa.to_csv(os.path.join(OUT, f"segment_auc_{ck}.csv"), index=False)
        pd.DataFrame(err_rows).to_csv(os.path.join(OUT, f"segment_errors_{ck}.csv"), index=False)
        piv = sa.pivot(index="model", columns="segment", values="roc_auc").loc[models, [f"{c}={v}" for c, v in segs]]
        fig, ax = plt.subplots(figsize=(15, 5.5))
        im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(piv)))
        ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                if not np.isnan(piv.values[i, j]):
                    ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=6.5)
        fig.colorbar(im, label="ROC-AUC inside the segment")
        ax.set_title(f"Where does each model rank flights well or badly? ({ck}, pooled validation months)")
        savefig(fig, os.path.join(OUT, f"segment_auc_{ck}.png"))

        W = np.column_stack([wrong[m] for m in models])
        jac = pd.DataFrame(index=models, columns=models, dtype=float)
        for i, j in itertools.product(range(len(models)), repeat=2):
            jac.iloc[i, j] = (W[:, i] & W[:, j]).sum() / max((W[:, i] | W[:, j]).sum(), 1)
        n_wrong = W.sum(axis=1)
        summary = {"flights": len(y), "wrong_for_all_models": int((n_wrong == len(models)).sum()),
                   "wrong_for_no_model": int((n_wrong == 0).sum()), "wrong_for_exactly_one": int((n_wrong == 1).sum()),
                   "share_wrong_for_all": float((n_wrong == len(models)).mean()), "share_wrong_for_none": float((n_wrong == 0).mean())}
        jac.round(4).to_csv(os.path.join(OUT, f"error_overlap_{ck}.csv"))
        pd.Series(summary).to_csv(os.path.join(OUT, f"error_overlap_summary_{ck}.csv"), header=["value"])
        print(summary)
        fig, ax = plt.subplots(figsize=(7.5, 6))
        im = ax.imshow(jac.values.astype(float), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models, fontsize=8)
        for i in range(len(models)):
            for j in range(len(models)):
                ax.text(j, i, f"{jac.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, label="Jaccard overlap of the two models' mistakes")
        ax.set_title(f"Do different models fail on the same flights? ({ck})")
        savefig(fig, os.path.join(OUT, f"error_overlap_{ck}.png"))

        hard = n_wrong == len(models)
        prof = pd.DataFrame({"all flights": [meta.y.mean(), (meta.previous_leg == "not landed by T").mean(), meta.dep_hour.mean(),
                                             meta.DISTANCE.median(), (meta.hour_band == "00-06").mean()],
                             "flights every model gets wrong": [meta.y[hard].mean(), (meta.previous_leg[hard] == "not landed by T").mean(),
                                                                meta.dep_hour[hard].mean(), meta.DISTANCE[hard].median(),
                                                                (meta.hour_band[hard] == "00-06").mean()]},
                            index=["late rate", "share with previous leg not landed by T", "mean departure hour", "median distance (miles)",
                                   "share departing 00:00-06:59"])
        prof.to_csv(os.path.join(OUT, f"hard_flights_{ck}.csv"))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, r in zip(axes, ["late rate", "share with previous leg not landed by T", "median distance (miles)"]):
            ax.bar(["all flights", "wrong for\nevery model"], prof.loc[r], color=["#9ecae1", "#08519c"])
            ax.set_title(r, fontsize=9)
            for i, v in enumerate(prof.loc[r]):
                ax.text(i, v, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        fig.suptitle(f"What do the flights every model misjudges have in common? ({ck})")
        savefig(fig, os.path.join(OUT, f"hard_flights_{ck}.png"))


if __name__ == "__main__":
    main()
