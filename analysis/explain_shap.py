"""Analysis C: SHAP explanations of the best model -> results/analysis/shap_*.csv/.png.

    python analysis/explain_shap.py [--checkpoints T30 T360]

The best tuned model is refitted on one evaluation fold (config analysis.shap_fold) and explained on a random sample of
that fold's validation month (analysis.shap_sample_rows). SHAP values come from the library's own tree contributions
(XGBoost, LightGBM, CatBoost) or shap.TreeExplainer (sklearn trees). Development data only.
Outputs: shap_importance_<ckpt>.csv, shap_importance_<ckpt>.png (global bar chart), shap_dependence_<ckpt>.png.
"""
import argparse
import os

from common import (Xy, cfg, checkpoints, fit_predict, load, np, out_dir, pd, plt, ranked_models, rolling_folds, savefig,
                    tuned_params)
from model.data import categorical
from model.preprocess import output_feature_names

OUT = out_dir("analysis")
SUPPORTED = ("xgboost", "lightgbm", "catboost", "random_forest", "gradient_boosting", "decision_tree")


def shap_values(name, clf, Xt):
    if name == "xgboost":
        import xgboost as xgb
        return clf.get_booster().predict(xgb.DMatrix(Xt, enable_categorical=True), pred_contribs=True)[:, :-1]
    if name == "lightgbm":
        return clf.predict(Xt, pred_contrib=True)[:, :-1]
    if name == "catboost":
        from catboost import Pool
        return clf.get_feature_importance(Pool(Xt, cat_features=categorical()), type="ShapValues")[:, :-1]
    import shap
    sv = shap.TreeExplainer(clf).shap_values(np.asarray(Xt))
    return sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=None)
    a = ap.parse_args()
    ac = cfg()["analysis"]
    for ck in a.checkpoints or checkpoints():
        name = next(m for m in ranked_models(ck) if m in SUPPORTED)
        d = load(ck)
        X, y = Xy(d)
        fold = next(rolling_folds(d, only=[ac["shap_fold"]]))
        pipe, _, _ = fit_predict(name, X, y, fold, tuned_params(ck).get(name, {}), seed=ac["seed"])
        rng = np.random.default_rng(ac["seed"])
        pick = np.sort(rng.choice(fold.valid_idx, size=min(ac["shap_sample_rows"], len(fold.valid_idx)), replace=False))
        Xs = X.iloc[pick]
        prep = pipe[:-1]
        Xt = prep.transform(Xs)
        names = list(Xt.columns) if hasattr(Xt, "columns") else output_feature_names(prep, Xs)
        sv = shap_values(name, pipe.named_steps["clf"], Xt)
        imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(os.path.join(OUT, f"shap_importance_{ck}.csv"), index=False)
        print(f"\n{ck} {name}: SHAP on {len(pick):,} rows of fold {fold.name}\n" + imp.head(10).to_string(index=False))

        top = imp.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top.feature, top.mean_abs_shap, color="#4c78a8")
        ax.set_xlabel("mean |SHAP value| (log-odds)")
        ax.set_title(f"Global feature importance, {name}, {ck}")
        savefig(fig, os.path.join(OUT, f"shap_importance_{ck}.png"))

        feats = [f for f in ac["shap_dependence_features"] if f in names]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, f in zip(axes.ravel(), feats):
            x = np.asarray(Xs[f], dtype=float)
            s = sv[:, names.index(f)]
            ax.scatter(x, s, s=3, alpha=0.2, color="#4c78a8")
            ok = ~np.isnan(x)
            if ok.sum() > 50:
                edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, 21)))
                idx = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
                ax.plot([x[ok][idx == b].mean() for b in range(len(edges) - 1)],
                        [s[ok][idx == b].mean() for b in range(len(edges) - 1)], color="red", lw=2, label="binned mean")
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_xlabel(f)
            ax.set_ylabel("SHAP value")
            ax.set_title(f"{f} ({ck}, {int(np.isnan(x).sum()):,} missing)")
            ax.legend(fontsize=8)
        for ax in axes.ravel()[len(feats):]:
            ax.axis("off")
        savefig(fig, os.path.join(OUT, f"shap_dependence_{ck}.png"))


if __name__ == "__main__":
    main()
