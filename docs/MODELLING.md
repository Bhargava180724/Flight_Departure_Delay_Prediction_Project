# Modelling (Phase 1: foundation)

Everything here only **reads** the frozen data-v1 files.

```
pip install pyarrow scikit-learn xgboost lightgbm catboost pytest
python -m pytest -q                        # leakage / sanity tests (about 1.5 min)
python run_cv.py --models majority logreg  # 5 rolling folds x 3 seeds, both checkpoints
```

## Files

| File | What it does |
|---|---|
| `src/model/data.py` | `load("T30")` returns development rows only and checks the file hash against `data_manifest.json`. `load(..., final=True)` adds the test period and is for the single final run only. `FEATURE_GROUPS` (schedule / aircraft / airport_load / weather) for the ablation study. |
| `src/model/folds.py` | Five evaluation folds from `split_manifest.json`: validate on Jul, Aug, Sep, Oct, Nov; train on every dev flight before (month start − 1 day). Plus a separate **tuning fold** (validate June, train Jan–May) so hyper-parameters are never chosen on a reported month. |
| `src/model/preprocess.py` | Fitted inside each training fold as the first pipeline step. `linear`: median impute + missing flags + scaling, one-hot (`AIRLINE`, `ORIGIN_AIRPORT`, `wx_skyc1`), cross-fitted target encoding for `DESTINATION_AIRPORT`. `tree`: same without scaling, ordinal codes. `native`: pandas categories learned on the training fold (LightGBM, XGBoost). `catboost`: strings. |
| `configs/modelling.json` | **Every modelling setting**: seeds, tuning fold dates, preprocessing options, feature groups, and per model the preprocessing kind, default (untuned) parameters and training subsample size (AdaBoost and GradientBoosting 400k rows, Random Forest 1M; the full validation month is always used). |
| `src/model/config.py` | Reads the config (`--config` or `FDDP_CONFIG` to use another file). |
| `src/model/models.py` | All 10 models as pipelines: majority, logreg, pca_logreg, decision_tree, random_forest, adaboost, gradient_boosting, xgboost, lightgbm, catboost. Only maps each name to its library class. |
| `src/model/metrics.py` | ROC-AUC, PR-AUC, PR-lift (= PR-AUC / base rate, comparable across months), Brier score; `summarize()` gives mean ± std over folds × seeds. |
| `run_cv.py` | model × checkpoint × fold × seed → `results/cv/cv_<checkpoint>.csv` (one row per run, saved after each run, finished runs skipped) and `results/cv/summary.csv`. |
| `tests/test_phase1.py` | Dev-only loading, test rows only with `final=True`, gap respected in every fold, preprocessing learns categories from training rows only, majority baseline gives ROC-AUC 0.5 and PR-AUC = base rate. |

## Where values come from (nothing is typed into the code)

| Value | Source |
|---|---|
| Features, categoricals, label, checkpoints | `feature_spec.json` |
| Test start, gap, evaluation folds | `split_manifest.json` |
| Columns that must never be inputs | `column_audit.csv` (role ≠ input) |
| File hashes | `data_manifest.json` |
| Seeds, tuning fold, preprocessing, feature groups, model settings, output folder | `configs/modelling.json` |

## Useful commands

```
python run_cv.py --models lightgbm --checkpoints T30 --seeds 0            # one model, one checkpoint
python run_cv.py --models logreg --folds 11 --train-subsample 200000      # quick smoke test
python run_cv.py --models xgboost --params configs/best_params.json       # with tuned parameters
python run_cv.py --models catboost --overwrite                            # redo finished runs
```

Tuned parameters file format (plain keys go to the classifier, `step__param` keys to that step):

```json
{"lightgbm": {"num_leaves": 63, "learning_rate": 0.03},
 "pca_logreg": {"pca__n_components": 20, "C": 0.5}}
```

If the frozen files are in another folder, pass `--data-dir <folder>` or set the `FDDP_DATA` environment variable.

## Protocol rules

1. Tune on the tuning fold (June) only, with the same budget for every model.
2. Report the five evaluation folds × 3 seeds as mean ± std, for both checkpoints.
3. The test period is used once, by the final script, after all choices are fixed.
