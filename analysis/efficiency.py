"""Analysis C (model efficiency, all models) with a permutation-importance bonus (analysis F, all models).

    python analysis/efficiency.py [--checkpoints T30 T360] [--models ...] [--no-perm]

Run it on an IDLE machine (nothing else running) so the timings are clean. For every model and checkpoint it fits the
tuned model once on the training rows of one evaluation fold (config analysis.shap_fold, the largest, November), then measures:
  fit_seconds        wall-clock training time
  predict_seconds    time to score the whole validation month (median of 3 runs) and microseconds per flight
  single_flight_ms   latency of scoring one flight (median of 20 calls)
  model_size_mb      size of the pickled fitted pipeline (preprocessing + model)
  roc_auc / pr_auc   quality of that same fit on the validation month
Permutation importance (analysis F): for a fixed random sample of validation flights, each feature is shuffled in turn
and the drop in ROC-AUC is recorded (3 repeats), the same procedure for every model.
Output (results/efficiency/): efficiency_<ckpt>.csv, efficiency_summary.csv, perm_importance_<ckpt>.csv, charts.
Fitted models are saved to results/models/ (git-ignored) so the user interface can load them.
"""
import argparse
import os
import pickle
import time

import joblib
from sklearn.metrics import roc_auc_score

from common import (ROOT, Xy, cfg, checkpoints, build, load, np, out_dir, pd, plt, rolling_folds, savefig, score, subsample,
                    train_subsample, tuned_params)
from model.data import feature_groups, features
from model.models import MODELS

OUT = out_dir("efficiency")
MODEL_DIR = os.path.join(ROOT, "results", "models")
GPU = {"xgboost", "catboost"}


def group_of():
    return {f: g for g, cols in feature_groups().items() for f in cols}


def permutation(pipe, Xs, ys, repeats, seed):
    base = roc_auc_score(ys, pipe.predict_proba(Xs)[:, 1])
    rng = np.random.default_rng(seed)
    rows = {}
    for f in features():
        drops = []
        for _ in range(repeats):
            Xp = Xs.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            drops.append(base - roc_auc_score(ys, pipe.predict_proba(Xp)[:, 1]))
        rows[f] = float(np.mean(drops))
    return base, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--no-perm", action="store_true")
    ap.add_argument("--perm-rows", type=int, default=30000)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    ac = cfg()["analysis"]
    os.makedirs(MODEL_DIR, exist_ok=True)
    for ck in a.checkpoints or checkpoints():
        d = load(ck)
        X, y = Xy(d)
        fold = next(rolling_folds(d, only=[ac["shap_fold"]]))
        Xv, yv = X.iloc[fold.valid_idx], y[fold.valid_idx]
        rng = np.random.default_rng(ac["seed"])
        pick = rng.choice(len(Xv), size=min(a.perm_rows, len(Xv)), replace=False)
        Xs, ys = Xv.iloc[pick].reset_index(drop=True), yv[pick]
        rows, perm = [], []
        print(f"\n=== {ck}: fold {fold.name}, validation {len(Xv):,} flights")
        for name in a.models or MODELS:
            tr = subsample(fold.train_idx, train_subsample(name), ac["seed"])
            pipe = build(name, seed=ac["seed"], params=tuned_params(ck).get(name, {}))
            t0 = time.perf_counter()
            pipe.fit(X.iloc[tr], y[tr])
            fit_s = time.perf_counter() - t0
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                p = pipe.predict_proba(Xv)[:, 1]
                times.append(time.perf_counter() - t0)
            pred_s = float(np.median(times))
            single = []
            for i in range(20):
                t0 = time.perf_counter()
                pipe.predict_proba(Xv.iloc[[i]])
                single.append(time.perf_counter() - t0)
            size_mb = len(pickle.dumps(pipe, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6
            joblib.dump(pipe, os.path.join(MODEL_DIR, f"{ck}_{name}_fold{fold.name}.joblib"))
            m = score(yv, p)
            rows.append({"checkpoint": ck, "model": name, "hardware": "GPU" if name in GPU else "CPU", "n_train": len(tr),
                         "fit_seconds": round(fit_s, 2), "predict_seconds_month": round(pred_s, 3),
                         "microseconds_per_flight": round(pred_s / len(Xv) * 1e6, 2),
                         "single_flight_ms": round(float(np.median(single)) * 1e3, 2), "model_size_mb": round(size_mb, 2),
                         "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"]})
            print(f"{ck} {name:18s} fit {fit_s:7.1f}s  score month {pred_s:6.2f}s  {size_mb:8.1f} MB  ROC {m['roc_auc']:.4f}")
            if not a.no_perm and name != "majority":
                base, drops = permutation(pipe, Xs, ys, a.repeats, ac["seed"])
                g = group_of()
                perm += [{"checkpoint": ck, "model": name, "feature": f, "group": g[f], "roc_drop": v, "base_roc_sample": base}
                         for f, v in drops.items()]
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"efficiency_{ck}.csv"), index=False)
            if perm:
                pd.DataFrame(perm).to_csv(os.path.join(OUT, f"perm_importance_{ck}.csv"), index=False)
        make_charts(ck)
    frames = [pd.read_csv(os.path.join(OUT, f"efficiency_{c}.csv")) for c in checkpoints() if os.path.exists(os.path.join(OUT, f"efficiency_{c}.csv"))]
    pd.concat(frames).to_csv(os.path.join(OUT, "efficiency_summary.csv"), index=False)


def make_charts(ck):
    e = pd.read_csv(os.path.join(OUT, f"efficiency_{ck}.csv"))
    e = e[e.model != "majority"].sort_values("roc_auc", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, col, title in zip(axes, ("fit_seconds", "microseconds_per_flight", "model_size_mb"),
                              ("Training time (s)", "Scoring time (microseconds per flight)", "Model size (MB)")):
        ax.barh(e.model, e[col], color=["#d95f02" if h == "GPU" else "#1b9e77" for h in e.hardware])
        ax.set_xscale("log")
        ax.invert_yaxis()
        ax.set_title(f"{title}, {ck}")
        for i, v in enumerate(e[col]):
            ax.text(v, i, f" {v:,.1f}", va="center", fontsize=8)
    axes[0].set_xlabel("orange = GPU, green = CPU")
    savefig(fig, os.path.join(OUT, f"fig_efficiency_{ck}.png"))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(e.fit_seconds, e.roc_auc, s=np.sqrt(e.model_size_mb) * 25 + 20, alpha=0.6, c=["#d95f02" if h == "GPU" else "#1b9e77" for h in e.hardware])
    for r in e.itertuples():
        ax.annotate(r.model, (r.fit_seconds, r.roc_auc), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("training time (s, log scale)")
    ax.set_ylabel("ROC-AUC on the validation month")
    ax.set_title(f"Accuracy against cost ({ck}); bubble size = model size")
    ax.grid(alpha=0.3)
    savefig(fig, os.path.join(OUT, f"fig_tradeoff_{ck}.png"))
    pth = os.path.join(OUT, f"perm_importance_{ck}.csv")
    if os.path.exists(pth):
        p = pd.read_csv(pth).pivot(index="model", columns="feature", values="roc_drop")
        top = p.mean().sort_values(ascending=False).head(12).index
        p = p[top].loc[[m for m in e.model if m in p.index]]
        fig, ax = plt.subplots(figsize=(12, 5.5))
        im = ax.imshow(p.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels(top, rotation=45, ha="right")
        ax.set_yticks(range(len(p)))
        ax.set_yticklabels(p.index)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{p.values[i, j]:.3f}", ha="center", va="center", color="white", fontsize=7)
        fig.colorbar(im, label="drop in ROC-AUC when the feature is shuffled")
        ax.set_title(f"Permutation importance by model ({ck})")
        savefig(fig, os.path.join(OUT, f"fig_perm_importance_{ck}.png"))


if __name__ == "__main__":
    main()
