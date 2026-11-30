"""Analysis E: time drift. Expanding window (all earlier data) vs training on only the last N days before each validation month.

    python analysis/time_drift.py [--checkpoints T30 T360]

N is config analysis.drift_recent_days. Best tuned model, seed 0, the five evaluation folds. The expanding-window scores are
taken from the tuned CV results when present. Output: results/analysis/drift_<ckpt>.csv, drift_<ckpt>.png.
"""
import argparse
import os

from common import (Xy, cfg, checkpoints, cv_results, fit_predict, load, np, out_dir, pd, plt, ranked_models, rolling_folds,
                    savefig, score, tuned_params, TUNED)

OUT = out_dir("analysis")
MONTHS = {"7": "Jul", "8": "Aug", "9": "Sep", "10": "Oct", "11": "Nov"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=None)
    a = ap.parse_args()
    ac = cfg()["analysis"]
    cv = cv_results(TUNED)
    for ck in a.checkpoints or checkpoints():
        name = ranked_models(ck)[0]
        params = tuned_params(ck).get(name, {})
        d = load(ck)
        X, y = Xy(d)
        times = d["sched_dep_utc"]
        rows = []
        for fold in rolling_folds(d):
            ex = cv[(cv.checkpoint == ck) & (cv.model == name) & (cv.fold == fold.name) & (cv.seed == ac["seed"])]
            if len(ex):
                exp = ex.iloc[0][["roc_auc", "pr_auc"]].to_dict()
            else:
                _, p, _ = fit_predict(name, X, y, fold, params, seed=ac["seed"])
                exp = score(y[fold.valid_idx], p)
            recent_idx = fold.train_idx[(times.iloc[fold.train_idx] >= fold.train_end - pd.Timedelta(days=ac["drift_recent_days"])).to_numpy()]
            rf = type(fold)(fold.name, recent_idx, fold.valid_idx, fold.train_end, fold.valid_start, fold.valid_end)
            _, p, _ = fit_predict(name, X, y, rf, params, seed=ac["seed"], n_train=None)
            rec = score(y[fold.valid_idx], p)
            rows.append({"checkpoint": ck, "model": name, "fold": fold.name, "n_train_expanding": len(fold.train_idx),
                         "n_train_recent": len(recent_idx), "roc_expanding": exp["roc_auc"], "roc_recent": rec["roc_auc"],
                         "pr_expanding": exp["pr_auc"], "pr_recent": rec["pr_auc"]})
            print(f"{ck} {name} fold {fold.name:>2s}: ROC expanding {exp['roc_auc']:.4f} vs last-{ac['drift_recent_days']}d {rec['roc_auc']:.4f}")
        t = pd.DataFrame(rows)
        t["roc_diff_recent_minus_expanding"] = t.roc_recent - t.roc_expanding
        t.to_csv(os.path.join(OUT, f"drift_{ck}.csv"), index=False)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        lab = [MONTHS.get(f, f) for f in t.fold]
        ax.plot(lab, t.roc_expanding, marker="o", label="expanding window (all earlier data)")
        ax.plot(lab, t.roc_recent, marker="s", label=f"last {ac['drift_recent_days']} days only")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"Does older data help? {name}, {ck}")
        ax.legend()
        ax.grid(alpha=0.3)
        savefig(fig, os.path.join(OUT, f"drift_{ck}.png"))
        print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
