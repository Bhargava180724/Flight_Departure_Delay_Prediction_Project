"""Analysis B: calibration of the top models -> results/analysis/calibration_*.csv/.png.

    python analysis/calibration.py [--checkpoints T30 T360]

For each evaluation fold the training rows are split by time: the model is fitted on the earliest part and the calibrator
(isotonic or Platt/sigmoid) on the latest part (config analysis.calibration_fraction), so nothing from the validation
month is used. Brier score and expected calibration error are compared for raw / isotonic / Platt predictions on the
validation month. Development data only.
"""
import argparse
import os

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from common import (Xy, cfg, checkpoints, ece, load, np, out_dir, pd, plt, ranked_models, reliability, rolling_folds,
                    savefig, score, subsample, train_subsample, tuned_params, build)

OUT = out_dir("analysis")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=None)
    a = ap.parse_args()
    ac = cfg()["analysis"]
    rows = []
    for ck in a.checkpoints or checkpoints():
        models = ranked_models(ck)[:ac["top_models"]]
        d = load(ck)
        X, y = Xy(d)
        times = d["sched_dep_utc"].to_numpy()
        pooled = {m: {k: ([], []) for k in ("raw", "isotonic", "platt")} for m in models}
        for fold in rolling_folds(d):
            order = np.argsort(times[fold.train_idx], kind="stable")
            tr = fold.train_idx[order]
            cut = int(len(tr) * (1 - ac["calibration_fraction"]))
            fit_idx, cal_idx = tr[:cut], tr[cut:]
            for name in models:
                fi = subsample(fit_idx, train_subsample(name), ac["seed"])
                pipe = build(name, seed=ac["seed"], params=tuned_params(ck).get(name, {}))
                pipe.fit(X.iloc[fi], y[fi])
                p_cal = pipe.predict_proba(X.iloc[cal_idx])[:, 1]
                p_val = pipe.predict_proba(X.iloc[fold.valid_idx])[:, 1]
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal, y[cal_idx])
                platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_cal), y[cal_idx])
                variants = {"raw": p_val, "isotonic": iso.predict(p_val), "platt": platt.predict_proba(logit(p_val))[:, 1]}
                yv = y[fold.valid_idx]
                for method, pv in variants.items():
                    m = score(yv, pv)
                    rows.append({"checkpoint": ck, "model": name, "fold": fold.name, "method": method,
                                 "brier": m["brier"], "ece": ece(yv, pv, ac["calibration_bins"]),
                                 "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"]})
                    pooled[name][method][0].append(pv)
                    pooled[name][method][1].append(yv)
                print(f"{ck} {name:18s} fold {fold.name:>2s}: Brier raw {rows[-3]['brier']:.4f} "
                      f"iso {rows[-2]['brier']:.4f} platt {rows[-1]['brier']:.4f}")
        fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.8), squeeze=False)
        for ax, name in zip(axes[0], models):
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            for method, c in zip(("raw", "isotonic", "platt"), ("#e45756", "#4c78a8", "#54a24b")):
                mp, fr = reliability(np.concatenate(pooled[name][method][1]), np.concatenate(pooled[name][method][0]),
                                     ac["calibration_bins"])
                ax.plot(mp, fr, marker="o", color=c, label=method)
            ax.set_xlabel("mean predicted probability")
            ax.set_ylabel("observed LATE rate")
            ax.set_title(f"{name} ({ck})")
            ax.legend()
        savefig(fig, os.path.join(OUT, f"calibration_{ck}.png"))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "calibration_metrics.csv"), index=False)
    s = t.groupby(["checkpoint", "model", "method"])[["brier", "ece", "roc_auc", "pr_auc"]].mean().reset_index()
    s.to_csv(os.path.join(OUT, "calibration_summary.csv"), index=False)
    print("\n" + s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
