# Flight Departure Delay Prediction: complete project report

Status: all experimental work is finished (data freeze, baselines, tuning, tuned cross-validation, extra analysis, one final test run).
Not done: the written course report and viva preparation (Step 8 of the handbook).

Source of every statement: files in this repository (configs, CSVs, logs, scripts), the project handbook, and the data-preparation plan.
Where something comes only from the handbook or the preparation plan (the data-preparation phase was finished before the modelling work in this report), it is marked **(handbook)**.
Where something is my interpretation rather than a measured result, it is marked **(hypothesis, not tested)**.

---

## 1. The task

Predict, at a checkpoint **T** before a flight's scheduled departure, whether the flight will leave the gate **at least 15 minutes late**.

| Item | Value |
| --- | --- |
| Label | `LATE` = departure delay >= 15 minutes (binary) |
| Checkpoints | T-30 min (`T30`) and T-6 h (`T360`), same pipeline for both |
| Checkpoint rule | A feature may use only scheduled or static information, plus things already observed at or before T. Nothing about the flight's own actual departure, taxi, arrival or delay causes, and no statistic computed with data after T or from the test period. |
| Data | 2015 US DOT/BTS On-Time Performance data (Kaggle copy `aakashattuluri/ml-fddp-data`) plus hourly airport weather from the Iowa Environmental Mesonet (IEM) ASOS/METAR archive (downloaded 2026-11-26) |
| Subset | The 25 busiest origin airports |
| Split | Time only. Development: Jan 1 to Dec 6 2015. Gap: Dec 7. Test: Dec 8 to Dec 31 (2015-12-08 00:00 UTC onward) |
| Evaluation | 5 rolling folds (validate July, Aug, Sep, Oct, Nov), 3 seeds, mean ± std |
| Tuning | A separate June fold, never a reported month |
| Metrics | ROC-AUC and PR-AUC (required); PR-lift and Brier score (added) |
| Required models | Decision tree, Random forest, PCA vs no-PCA, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost (plus logistic regression and a majority-class baseline) |
| Marks (20) | Viva 5, EDA and preprocessing 2, benchmark 5, effort 2, extra analysis 6 |

PR-lift = PR-AUC divided by the base rate (the share of late flights in the scored period). A constant or random model scores about 1.0. It makes PR-AUC comparable between months whose LATE rate differs.

---

## 2. Data and data preparation (phase finished before the modelling in this report) **(handbook, README, `src/prepare/`)**

The Kaggle notebook was converted into scripts in `src/prepare/`, run by `run_prepare.py` (it needs about 16 GB RAM and was run on Kaggle with Python 3.13.18). The result was frozen as **data-v1** and checksummed.

### 2.1 Raw files

| File | Shape | Content |
| --- | --- | --- |
| `flights.csv` | 5,819,079 rows × 31 columns | One row per scheduled flight, 2015 |
| `airports.csv` | 322 × 7 | Code, name, city, state, country, latitude, longitude |
| `airlines.csv` | 14 × 2 | Carrier code and name |

Full-file profile (`profile.json`, step P1): 5,819,079 rows, overall LATE rate 0.1842.

### 2.2 Preparation steps and what each decided

| Step | Script | What it does and why |
| --- | --- | --- |
| P1 | `p1_profile.py` | Profiles the whole file (monthly profile, cancelled and diverted rates, base rate, delay percentiles). An earlier look at only the first 200,000 rows (1 to 13 January) was rejected as unrepresentative (winter storms). |
| P1b | `p1b_airport_ids.py` | October's `ORIGIN_AIRPORT`/`DESTINATION_AIRPORT` are numeric IDs, not IATA codes (486,165 rows affected). They are mapped to IATA codes by matching the same flights in September and November (key: airline, flight number, scheduled departure, scheduled arrival, distance) with a majority vote of at least 0.8. **2,473 rows could not be mapped and are dropped.** Also chooses the top 25 origins. |
| (zones) | `timezones.py` | The data has no time-zone column. Zone per airport = state default plus overrides for 24 airports in states that span two zones. Validated against `SCHEDULED_TIME` on January flights (standard time, no daylight-saving noise). The check found that South Bend (SBN) is Eastern, so it stays on the Indiana state default instead of the Central override. |
| P3 | `p3_utc_label.py` | Times are local HHMM integers with midnight wrap, so HHMM values are never subtracted. A local datetime is built, converted to UTC per airport zone, and actual times are derived by adding delay minutes. `LATE = DEPARTURE_DELAY >= 15`. The 2,473 unmapped October rows are dropped here. |
| P4 | `p4_features.py` | Builds the checkpoint-safe features (section 3). |
| P2 | `p2_weather.py` | Downloads IEM METAR for the subset airports (2014-12-30 to 2016-01-02 UTC, batches of 10 stations, fields: tmpf, dwpf, relh, drct, sknt, gust, vsby, p01i, skyc1) into `weather/batch_*.csv`. |
| P5 | `p5_weather_join.py` | **Backward-only as-of join** of weather to T per origin, **3-hour tolerance**, plus `wx_age_min` (age of the observation at T). **11 rows dropped** where a daylight-saving change makes the local time ambiguous or non-existent (no UTC time). |
| P6/P7 | `p6_p7_filter_split.py` | Row filters (waterfall below), restriction to the 25 origins, split tags (`dev`/`gap`/`test`) and fold boundaries. |
| P8 | `p8_checks.py` | Leakage and sanity checks (section 2.5). |
| P9/P10 | `p9_p10_freeze.py` | Column audit, frozen files, SHA-256 checksums, read-only. |

### 2.3 Row-count waterfall (`data_manifest.json`)

| Stage | T30 | T360 |
| --- | --- | --- |
| Start of P6 waterfall (after dropping the 2,473 unmapped and 11 ambiguous-time rows) | 5,816,595 | 5,816,595 |
| Not cancelled | 5,726,724 | 5,726,724 |
| Has a departure delay | 5,726,724 | 5,726,724 |
| Has a UTC time | 5,726,724 | 5,726,724 |
| Departed after T (flights that left before T cannot be predicted at T; reported as a small loss) | 5,726,443 | 5,726,724 |
| In the 25-airport subset (final rows) | **3,584,609** | **3,584,630** |

- **Cancelled flights** are dropped (required by the brief). They are kept in the working table until the schedule-based features are computed, because at T it was not yet known which flights would be cancelled. 3,731 cancelled flights carry a departure time.
- **Diverted flights are kept.** They did depart, so they have a valid label. There is no diverted filter in the waterfall. `DIVERTED` is used only for bookkeeping.
- Subset list (by operated-flight count): ATL, ORD, DFW, DEN, LAX, SFO, PHX, IAH, LAS, MSP, MCO, SEA, DTW, BOS, EWR, CLT, LGA, SLC, JFK, BWI, MDW, DCA, FLL, SAN, MIA.

### 2.4 The split

| Split | T30 | T360 |
| --- | --- | --- |
| Development (Jan 1 to Dec 6) | 3,344,229 | 3,344,247 |
| Gap (Dec 7) | 10,078 | 10,079 |
| Test (Dec 8 to Dec 31, starts 2015-12-08 00:00 UTC) | 230,302 | 230,304 |

LATE rate: development 0.1943, test 0.2403. The test period is later in the year than every validation month and has a higher LATE rate (24% vs 13 to 23%).

Validation months (T30): July 0.2309, Aug 0.2085, Sep 0.1358, Oct 0.1324, Nov 0.1579. Tuning month June: about 0.2546.

### 2.5 Leakage and sanity tests (P8) **(handbook)**

Brute-force recomputation of the airport-load features for 200 random flights; assertion that `prev_landed_by_T == 1` implies the previous actual arrival is at or before T; `wx_age_min >= 0` everywhere; the feature list contains no forbidden column; a single-feature screen (depth-limited tree per feature, strongest feature about 0.73 ROC-AUC, so no feature gives the label away); T-30 scores higher than T-6 h. All passed at freeze time.

### 2.6 The freeze principle

The frozen files contain **no learned statistics**: only deterministic, per-row, causal values. Imputation, scaling, encoding and PCA are fitted inside each training fold at modelling time. Route-level or carrier-level historical averages are deliberately not precomputed, because they would be fitted statistics that could use data from the future of a fold.

Frozen files (checksums in `data_manifest.json`, checked by `verify_freeze.py`, which reports ALL CHECKS PASSED): `features_T30.parquet`, `features_T360.parquet`, `feature_spec.json`, `split_manifest.json`, `column_audit.csv`, `data_manifest.json`. Git had converted JSON/CSV files to CRLF on Windows, which changed their checksums, so `.gitattributes` marks `*.json` and `*.csv` as `-text` and `*.parquet` as `binary`.

---

## 3. Features (25 whitelisted inputs) and the column audit

Only columns with role "input" in `column_audit.csv` may be features; `Xy()` asserts this. Feature groups (from `configs/modelling.json`, used by the ablation):

| Group | Features | Type |
| --- | --- | --- |
| schedule (10) | `dep_hour`, `dow`, `MONTH`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `DISTANCE`, `SCHEDULED_TIME`, `origin_sched_deps_hr`, `turn_slack_min` | known in advance / static |
| aircraft (2) | `prev_landed_by_T`, `prev_arr_delay_T` | observed by T |
| airport_load (3) | `origin_dep_cnt_120`, `origin_late_rate_120`, `origin_mean_delay_120` | observed by T |
| weather (10) | `wx_tmpf`, `wx_dwpf`, `wx_relh`, `wx_drct`, `wx_sknt`, `wx_gust`, `wx_vsby`, `wx_p01i`, `wx_skyc1`, `wx_age_min` | observed by T |

Categorical features: `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `wx_skyc1`.

How the checkpoint rule is enforced **(handbook, `p4_features.py`)**:

- `origin_sched_deps_hr`: scheduled departures at the origin in that UTC hour, from the published schedule (computed on the table that still contains cancelled flights).
- `turn_slack_min`: scheduled arrival of the aircraft's previous leg to this flight's scheduled departure (all scheduled, so allowed).
- `prev_arr_delay_T`: the previous leg's arrival delay, **only if its actual arrival was at or before T**, otherwise missing; `prev_landed_by_T` is the flag.
- Airport load: count, late rate and mean delay of flights from the same origin that **actually departed at or before T within the last 120 minutes**. A flight never counts itself, because its own departure is after T.
- Weather: the latest observation at or before T (at most 3 hours old); `wx_age_min` is its age.

Never inputs: the label, `DEPARTURE_DELAY`, `DEPARTURE_TIME`, taxi/wheels/air-time/elapsed fields, the flight's own arrival fields, `CANCELLED`, `DIVERTED`, `CANCELLATION_REASON`, and the five delay-cause columns (70% missing in the same rows in the January sample, so even their missingness leaks the outcome). `TAIL_NUMBER` is a key only. `column_audit.csv` lists every column with its type and justification. The delay-cause and diverted columns stay in the frozen file only for post-hoc analysis.

---

## 4. Exploratory data analysis (`analysis/eda.py` -> `results/eda/`, development data only)

Charts and tables: `late_rate_by_group.png/.csv`, `delay_distribution.png`, `missing_values.png/.csv`, `weather_coverage_by_airport.png/.csv`, `late_rate_vs_weather.png`, `late_rate_vs_prev_delay.png/.csv`.

Key findings (T30 development data, 3,344,229 flights, LATE rate 0.1943):

| Pattern | Evidence |
| --- | --- |
| Month | LATE rate: Jan 0.211, Feb 0.238, Mar 0.207, Apr 0.178, May 0.192, **Jun 0.255**, Jul 0.231, Aug 0.207, **Sep 0.136, Oct 0.132**, Nov 0.159, Dec 1 to 6: 0.144 |
| Day of week | Lowest on Saturday (0.173), highest on Monday (0.208), Thursday (0.207) and Friday (0.203) |
| Hour of day (local scheduled) | Rises from 0.06 at 05:00 to 0.28 at 18:00 to 20:00, then falls to 0.205 at 23:00 (delays build up through the day) |
| Airline | Lowest: HA 0.077, AS 0.112, DL 0.149, US 0.150. Highest: NK 0.282, UA 0.246, WN 0.232, F9 0.229 |
| Origin | Lowest: SLC 0.118, MSP 0.144, SEA 0.148, DCA 0.155. Highest: BWI 0.239, MDW 0.235, ORD 0.234, EWR 0.230, MIA 0.225 |
| Previous-leg delay (the strongest signal at T30) | LATE rate about 0.08 when the previous leg arrived 15 to 30 min early, 0.12 when 0 to 5 min late, 0.17 for 5 to 15 min, **0.24 for 15 to 30 min**, about 0.2 beyond; **0.786 when the previous leg had not landed by T (413,246 flights)** |
| Weather | LATE rate rises with wind speed (about 0.16 in the calmest decile to about 0.25 in the windiest), with gusts and with precipitation, and falls as visibility improves (see `late_rate_vs_weather.png`) |

Missing values (share of flights, T30 / T360): `wx_gust` 87% / 90% (gusts are only reported in strong wind), `prev_arr_delay_T` **12.4% / 80.5%** (the previous leg has usually not landed 6 hours before departure), `origin_late_rate_120` and `origin_mean_delay_120` 1.3% / 18.8% (no departures yet in the window), `wx_drct` 3.9% / 3.4%; everything else under 0.2%.

Weather coverage: every one of the 25 origins has weather for 99.9% to 100% of flights, with a median observation age of 26 to 34 minutes (mean 29), consistent with hourly METAR reports.

---

## 5. Modelling framework (`src/model/`, `configs/modelling.json`)

Everything the model sees comes from the frozen files; every setting comes from `configs/modelling.json` (nothing is typed into the code). `load()` returns development rows only and verifies the file hash; test rows are returned only by `load(..., final=True)`, which only `run_final.py` calls. The gap rows are never returned.

### 5.1 Folds (`folds.py`)

Time-only, forward-chaining. For each validation month the training set is every development flight scheduled before (month start minus 1 day). The code asserts the order and that only `dev` rows are used.

| Fold | Validation month | Training rows (T30) | Validation rows | LATE rate |
| --- | --- | --- | --- | --- |
| 7 | July | 1,754,119 | 322,635 | 0.2309 |
| 8 | August | 2,076,332 | 317,706 | 0.2085 |
| 9 | September | 2,394,269 | 290,746 | 0.1358 |
| 10 | October | 2,685,514 | 303,901 | 0.1324 |
| 11 | November | 2,991,341 | 287,697 | 0.1579 |

A separate **tuning fold** (June: train Jan to May 31, 1,445,362 rows; validate June, 309,988 rows) is used only for tuning. The code refuses it if it overlaps an evaluation fold.

### 5.2 Preprocessing (fitted inside every training fold; `preprocess.py`)

Each preprocessor is the first step of a scikit-learn `Pipeline`, so `fit` learns medians, scalers, encodings and category lists from the training rows only. Settings (`configs/modelling.json` -> `preprocessing`): median imputation, missing-value indicator columns, "missing" as the missing-category label, one-hot minimum frequency 100, target encoding for `DESTINATION_AIRPORT` with 5 cross-fitting folds.

| Kind | Used by | What happens |
| --- | --- | --- |
| `none` | majority baseline | Features pass through untouched |
| `linear` | logistic regression, PCA + logistic regression | Numeric: median imputation (with a missing-indicator column per column that had gaps) then standard scaling. Low-cardinality categoricals (`AIRLINE`, `ORIGIN_AIRPORT`, `wx_skyc1`): missing filled with "missing", then one-hot with unseen categories ignored and categories seen fewer than 100 times pooled. `DESTINATION_AIRPORT` (high cardinality): **cross-fitted target encoding** (5 shuffled folds, seeded) then scaling. The result is 82 input dimensions. |
| `tree` | decision tree, random forest, AdaBoost, scikit-learn Gradient Boosting | As above but no scaling, and ordinal codes (unseen = -1) instead of one-hot (these models cannot take NaN, so imputation is kept) |
| `native` | XGBoost, LightGBM | No imputation (the models handle NaN). Categoricals become pandas `category` with the category list **learned on the training fold**; values unseen in training become NaN |
| `catboost` | CatBoost | No imputation; categoricals passed as strings with missing = "missing"; CatBoost does its own ordered target encoding |

Why cross-fitted target encoding: encoding `DESTINATION_AIRPORT` with the training-set label mean would leak each row's own label into its feature; cross-fitting encodes every training row with statistics from the other folds. Why categories are learned on the training fold: a validation-only category would otherwise exist in the model's vocabulary.

The preprocessors also accept an optional column subset (`cols`), added for the ablation; behaviour with all columns is unchanged.

### 5.3 Models (10) and default settings

| Model | Preprocessing | Training rows | Default (untuned) settings |
| --- | --- | --- | --- |
| majority | none | all (runs once per fold, result cannot depend on the seed) | prior strategy |
| logreg | linear | all | C 1.0, max_iter 2000 |
| pca_logreg | linear | all | PCA keeping 95% variance, then C 1.0 |
| decision_tree | tree | all | max_depth 10, min_samples_leaf 500 |
| random_forest | tree | **1,000,000 subsample** | 300 trees, depth 18, min_samples_leaf 50, max_features sqrt |
| adaboost | tree | **400,000 subsample** | 200 trees of depth 3, learning rate 0.5 |
| gradient_boosting (scikit-learn) | tree | **400,000 subsample** | 200 trees, depth 4, learning rate 0.1, subsample 0.8 |
| xgboost | native | all | 600 trees, learning rate 0.05, depth 7, subsample 0.8, colsample 0.8, hist, **GPU (`device: cuda`)** |
| lightgbm | native | all | 600 trees, learning rate 0.05, 127 leaves, min child samples 200, subsample 0.8, colsample 0.8, **CPU** |
| catboost | catboost | all | 600 iterations, learning rate 0.08, depth 8, **GPU (`task_type: GPU`)** |

The subsamples exist because AdaBoost and scikit-learn Gradient Boosting are single-threaded and take 7 to 70 minutes per fit on millions of rows; the full validation month is always scored.

### 5.4 Resumable runs and variants

`run_cv.py` saves after every fit and skips finished runs, so a long job survives a stopped terminal. Skipping is **not** hardcoding: a skipped run is read from the CSV, and a changed setting needs `--overwrite` or a new `--variant`. A bug found in the original version matched finished runs on (model, fold, seed) only, so a tuned or smoke-test run would be skipped if a default run existed, and `--overwrite` could replace full-data rows with smoke-test rows. The fix adds a `variant` column (`default`, `default_sub200000`, `tuned`, `--variant name`), included in the skip check, `--overwrite` and the summary. Old result files without the column are read as `default`.

---

## 6. Work log and decisions, in order

### 6.1 Verification of the handbook's tests (before any new modelling)

- Ran every test in section 5 of the handbook on the remote server. The activated `.venv` is Python 3.6 and cannot run the project, so everything ran in **`.venv312`** (Python 3.12.16).
- `verify_freeze.py`: ALL CHECKS PASSED. `pytest`: 11 passed. The "old results still count as finished" check passed (every run skipped, summary matched the handbook's numbers). The smoke test (`--train-subsample 200000`) trained under its own variant, `--overwrite` replaced only that variant, and row counts were right.
- The fresh-clone check initially failed because the modelling code was not yet on GitHub; after it was pushed, a fresh clone passed (`ALL CHECKS PASSED`, `11 passed`).
- Verified that the results are real predictions, not cached: retrained runs reproduce the saved scores (and GPU XGBoost differs slightly from CPU XGBoost, as expected).
- `run_tests.sh` re-runs all the tests with `--overwrite` in a sandbox copy of the results (so real results cannot be overwritten), writing the logs to `logs/test_results/`.
- A GPU check confirmed XGBoost trains on the RTX 5060 Ti.

### 6.2 Hardware decisions (GPU where possible, CPU otherwise)

- XGBoost (`device: cuda`) and CatBoost (`task_type: GPU`) run on the GPU.
- scikit-learn models (AdaBoost, Gradient Boosting, random forest, decision tree, logistic regression, PCA) have no GPU implementation and run on the CPU. Gradient Boosting and AdaBoost are single-threaded.
- LightGBM could run in GPU mode, but it was kept on the CPU: it is a fast model, and switching would have meant redoing its finished work so the hardware matches across the table.
- The XGBoost default baselines were re-run on the GPU so the whole table uses one setup. T30 ROC-AUC moved from 0.8494 to 0.8505; T360 was unchanged at 0.7279 (normal CPU/GPU differences in the histogram algorithm).
- Whenever several heavy jobs ran at once, **thread counts were capped** (LightGBM and random forest at 6 to 12 threads) because two multi-threaded models on 24 cores made LightGBM stall (the CPU load average reached about 40).

### 6.3 Step 2: untuned baselines

All 10 models at both checkpoints (seed 0 for most models; LightGBM, XGBoost and logistic regression have 3 seeds). Results in section 7.

### 6.4 Step 3: tuning on June (`tune.py`)

- **Library:** Optuna 5.1.0 (released 11 days before use, so it satisfies the 7-day rule), TPE sampler, seed 0, model seed 0.
- **Budget:** 40 trials for every model and checkpoint (9 models; majority has nothing to tune), 18 studies in total. The same budget for every model, as the handbook requires.
- **Objective:** ROC-AUC on the June fold. It does not depend on the LATE rate, which differs between June and later months. PR-AUC, PR-lift, Brier and fit time are stored for every trial.
- **Search spaces:** in `configs/modelling.json` -> `tuning.search_spaces`, taken from the handbook (for example LightGBM: trees 200 to 1500, learning rate 0.01 to 0.2 log, leaves 31 to 511 log, min child samples 20 to 1000 log, subsample and colsample 0.5 to 1, lambda 1e-3 to 10 log).
- **Untuned June score** is computed for every model so the gain is measurable.
- **Slow models** are tuned on their configured subsample (random forest 1M, AdaBoost and Gradient Boosting 400k).
- **Resilience:** one SQLite database per model and checkpoint, so a stopped run resumes; only completed trials count towards the 40.
- **What happened:** LightGBM tuning stalled for more than an hour when too many multi-threaded jobs shared the CPU, so LightGBM and random forest were capped at 6 threads during tuning (a compute setting, not a tuned parameter) and restarted. The four single-threaded studies (AdaBoost and Gradient Boosting, both checkpoints) were each moved to run several trials of the same study in parallel (3 to 4 threads in one process) after roughly 23 to 31 completed trials, to use the idle cores. Finished trials were kept; the trials in flight at the restart were lost. **Consequence:** with parallel trials the order in which TPE sees results is not strictly deterministic, so an exact rerun may select slightly different parameters. The budget stayed at 40 completed trials per model (checked: every study has exactly 40 rows in its CSV; log lines such as "trial 41/40" are only a counter that includes the killed trials).
- **Output:** `configs/best_params_T30.json`, `configs/best_params_T360.json`, `results/tuning/` (per-trial CSVs, best and default JSONs, `tuning_summary.csv`, Optuna databases).

### 6.5 Step 4: tuned cross-validation

- The final benchmark: every model with its tuned parameters, 5 folds × 3 seeds, both checkpoints, variant `tuned` (`run_step4.sh`).
- To finish in hours instead of a day, six processes ran side by side with **separate output folders** (`results/cv_s4_*`), as the handbook prescribes for two machines, then were merged into `results/cv` (exact duplicates dropped). XGBoost and CatBoost ran on the GPU, everything else on the CPU, with LightGBM and random forest capped at 12 threads.
- **Because the models ran side by side, the `fit_seconds` column is inflated** compared with an idle machine. The scores are not affected. The ordering of fit times is still informative; absolute times are not clean.

### 6.6 Step 4 report (`analysis/benchmark_report.py`) and Step 5 (extra analysis)

Benchmark table, per-fold chart, paired comparison, PCA vs no-PCA and tuning gain (section 8), then analyses A to H (section 9), run as two parallel tracks (`run_step5.sh`).

### 6.7 Step 7: the single final test run (`run_final.py`)

- A dry-run mode (`--rehearsal`) uses only development data (the last 21 development days stand in as the test period, 50 bootstrap resamples) and never loads the real test rows; it was run on three models before the real run.
- Safeguards: requires `--confirm`; refuses to run again once `test_<ckpt>.csv` exists; writes `choices_<ckpt>.json` (models, tuned parameters, seeds, git commit `49200b4`, no uncommitted changes) **before** the test rows are touched; saves every prediction so a crash resumes without retraining or re-scoring.
- The test period was scored **once**. Nothing in the test result changed any model, parameter or feature.
- **Two restarts happened** (both are compute problems, not modelling changes): (1) LightGBM stalled when both checkpoint processes used all 24 cores, so both were restarted with LightGBM and random forest capped at 12 threads; finished predictions were reused and only the unfinished fits were retrained; (2) the T360 process crashed when CatBoost ran out of GPU memory because both processes used the 16 GB GPU at the same time, so it was restarted after the T30 process had freed the GPU. No test score was seen before these restarts for the affected models (their predictions had never been written).

### 6.8 Code and repository changes made during the work

New or changed files: `run_tests.sh`, `tune.py`, `run_step4.sh`, `run_step5.sh`, `run_ablation.py`, `run_final.py`, `analysis/` (`common.py`, `eda.py`, `benchmark_report.py`, `oof_predictions.py`, `threshold.py`, `error_analysis.py`, `calibration.py`, `explain_shap.py`, `time_drift.py`, `pca_sweep.py`, `class_imbalance.py`), `tests/test_phase2.py`, small changes to `src/model/preprocess.py` and `models.py` (optional `cols` argument), new `tuning`, `analysis` and `final` blocks in `configs/modelling.json`, `optuna` in `requirements.txt`, `.venv312/` in `.gitignore`.

Tests: 17 pass (11 original, 6 new: search spaces build, ablation conditions cover each group once, models fit on a feature subset, the final run refuses without `--confirm`).

Git history: `80913f7` initial, `afe123d` dataset, `d9d56cd`, `2a363a1` (byte-identical data), `16000f8` (preparation pipeline), `3f812e3` (modelling framework, variant fix, tests, configs, CV results), `5e98013` (tuning and analysis scripts), `f6ba266` (tuned CV results), `dd789e9` (benchmark report), `49200b4` (Step 5), `1c2c8e8` (Step 7 results and the 56 saved test prediction files). All pushed to `Aakash-cloud1/Flight_Departure_Delay_Prediction`.

---

## 7. Results before tuning (variant `default`, mean ROC-AUC over folds)

(table sorted by T30; at T360 XGBoost, 0.7279, is slightly ahead of CatBoost, 0.7264)

| Model | T30 | T360 |
| --- | --- | --- |
| lightgbm | 0.8515 | 0.7287 |
| catboost | 0.8511 | 0.7264 |
| xgboost (GPU) | 0.8505 | 0.7279 |
| gradient_boosting | 0.8417 | 0.7150 |
| random_forest | 0.8413 | 0.7138 |
| adaboost | 0.8316 | 0.7032 |
| decision_tree | 0.8291 | 0.6869 |
| logreg | 0.8129 | 0.6464 |
| pca_logreg | 0.8104 | 0.6366 |
| majority | 0.5000 | 0.5000 |

Checks that the pipeline is correct: majority ROC-AUC is exactly 0.5 and its PR-AUC equals each month's LATE rate; logistic regression on November gives 0.8150 on all rows and 0.8143 on 200k rows; seeds change results only in the 4th decimal, so the standard deviation mostly reflects month-to-month change.

---

## 8. Tuning and the final cross-validated benchmark

### 8.1 Tuning (June fold, ROC-AUC, 40 trials each)

| Model | T30 untuned -> tuned | T360 untuned -> tuned |
| --- | --- | --- |
| adaboost | 0.8492 -> 0.8538 | 0.7206 -> 0.7263 |
| catboost | 0.8660 -> 0.8671 | 0.7380 -> 0.7424 |
| decision_tree | 0.8435 -> 0.8477 | 0.7087 -> 0.7139 |
| gradient_boosting | 0.8568 -> 0.8598 | 0.7289 -> 0.7338 |
| lightgbm | 0.8654 -> 0.8673 | 0.7422 -> 0.7464 |
| logreg | 0.8337 -> 0.8338 | 0.6587 -> 0.6617 |
| pca_logreg | 0.8268 -> 0.8321 | 0.6460 -> 0.6616 |
| random_forest | 0.8560 -> 0.8585 | 0.7299 -> 0.7339 |
| xgboost | 0.8645 -> 0.8669 | 0.7421 -> 0.7466 |

Every model's best June score beats its untuned June score (the handbook's check). The gains are small (0.0001 to 0.016).

Selected parameters (T30 / T360), for the record:

| Model | T30 | T360 |
| --- | --- | --- |
| lightgbm | 1150 trees, lr 0.0155, 243 leaves, min child 134, subsample 0.671, colsample 0.508, lambda 0.68 | 1034 trees, lr 0.0104, 354 leaves, min child 196, subsample 0.569, colsample 0.617, lambda 0.0014 |
| xgboost | 1010 trees, lr 0.0113, depth 10, min child weight 4.3, subsample 0.578, colsample 0.559, lambda 0.0038 | 887 trees, lr 0.0101, depth 10, min child weight 75.4, subsample 0.620, colsample 0.601, lambda 0.059 |
| catboost | 1480 iterations, lr 0.0366, depth 10, l2 18.3 | 596 iterations, lr 0.0241, depth 10, l2 18.0 |
| random_forest | 372 trees, depth 24, min leaf 25, max features 0.5 | 450 trees, depth 21, min leaf 30, max features 0.5 |
| gradient_boosting | 393 trees, lr 0.0441, depth 6, subsample 0.917 | 296 trees, lr 0.0277, depth 6, subsample 0.669 |
| adaboost | 316 trees, lr 0.938, depth 4 | 280 trees, lr 0.625, depth 4 |
| decision_tree | depth 14, min leaf 306, ccp_alpha 0 | depth 14, min leaf 306, ccp_alpha 0 |
| logreg | C 0.0018 | C 0.0010 |
| pca_logreg | variance 0.989, C 0.0014 | variance 0.989, C 0.00135 |

### 8.2 The benchmark (tuned, 5 folds × 3 seeds, mean ± std; `results/benchmark/benchmark_table.md`)

T30:

| Model | ROC-AUC | PR-AUC | PR-lift | Brier |
| --- | --- | --- | --- | --- |
| lightgbm | 0.8528 ± 0.0107 | 0.6994 ± 0.0503 | 4.18 | 0.0837 |
| catboost | 0.8522 ± 0.0108 | 0.6978 ± 0.0501 | 4.18 | 0.0839 |
| xgboost | 0.8521 ± 0.0107 | 0.6985 ± 0.0501 | 4.18 | 0.0839 |
| gradient_boosting | 0.8441 ± 0.0113 | 0.6857 ± 0.0519 | 4.10 | 0.0858 |
| random_forest | 0.8432 ± 0.0113 | 0.6851 ± 0.0512 | 4.10 | 0.0859 |
| adaboost | 0.8359 ± 0.0116 | 0.6702 ± 0.0524 | 4.01 | 0.1581 |
| decision_tree | 0.8334 ± 0.0116 | 0.6702 ± 0.0519 | 4.01 | 0.0876 |
| logreg | 0.8131 ± 0.0130 | 0.6310 ± 0.0575 | 3.76 | 0.0923 |
| pca_logreg | 0.8111 ± 0.0131 | 0.6281 ± 0.0576 | 3.74 | 0.0926 |
| majority | 0.5000 | 0.1731 ± 0.0444 | 1.00 | 0.1443 |

T360:

| Model | ROC-AUC | PR-AUC | PR-lift | Brier |
| --- | --- | --- | --- | --- |
| lightgbm | 0.7308 ± 0.0087 | 0.4274 ± 0.0597 | 2.52 | 0.1227 |
| xgboost | 0.7299 ± 0.0088 | 0.4269 ± 0.0598 | 2.52 | 0.1227 |
| catboost | 0.7245 ± 0.0095 | 0.4184 ± 0.0609 | 2.46 | 0.1238 |
| random_forest | 0.7166 ± 0.0111 | 0.4092 ± 0.0620 | 2.41 | 0.1245 |
| gradient_boosting | 0.7160 ± 0.0099 | 0.4093 ± 0.0611 | 2.41 | 0.1246 |
| adaboost | 0.7071 ± 0.0105 | 0.3956 ± 0.0605 | 2.33 | 0.1614 |
| decision_tree | 0.6922 ± 0.0149 | 0.3806 ± 0.0612 | 2.24 | 0.1279 |
| logreg | 0.6465 ± 0.0161 | 0.2724 ± 0.0673 | 1.57 | 0.1393 |
| pca_logreg | 0.6403 ± 0.0148 | 0.2665 ± 0.0668 | 1.54 | 0.1393 |
| majority | 0.5000 | 0.1731 ± 0.0444 | 1.00 | 0.1443 |

Each model has 15 runs (majority has 5). The large standard deviations mostly reflect month-to-month change, not seed noise: all models dip in September and October, the low-LATE-rate months, and recover in November (`roc_by_fold_T30.png`, `roc_by_fold_T360.png`). ROC-AUC and PR-AUC rank months differently: September and October have the lowest ROC-AUC but the highest PR-lift (about 4.8 at T30), because their LATE rate is only 13%.

### 8.3 Paired comparison and tuning gain

- **Best vs runner-up (`paired_comparison.csv`):** at T30 LightGBM beats CatBoost by 0.0006 mean ROC-AUC and wins all 15 fold-seed pairs; at T360 LightGBM beats XGBoost by 0.0009 and wins all 15. The Wilcoxon signed-rank p-value is 6.1e-5 for both, which is the smallest value possible with 15 pairs. The wins are consistent but the effect is tiny, and the three seeds within a fold are not independent, so the p-value is optimistic. LightGBM, XGBoost and CatBoost are practically tied.
- **Tuning gain, seed 0 only, same folds (`tuning_gain.csv`):** positive for every model except CatBoost at T360 (-0.0020, the tuned model is slightly worse than the default; settings chosen on June did not transfer to July to November). Gains at T30 range from +0.0002 (logreg) to +0.0043 (decision tree); at T360 from +0.0001 (logreg) to +0.0055 (decision tree).
- **PCA vs no-PCA (`pca_vs_nopca.md`):** on the 82 input dimensions, PCA kept about 53 components (98.9% of the variance) and still lost a little: T30 0.8111 vs 0.8131, T360 0.6403 vs 0.6465 (PR-AUC 0.6281 vs 0.6310 and 0.2665 vs 0.2724).
- **AdaBoost's probabilities are badly calibrated** (Brier 0.158 and 0.161 against 0.084 to 0.092 and 0.123 to 0.139 for the others) although its ranking is decent.
- **Fit times** (`benchmark_table.md`) are inflated by parallel runs; their order is informative: XGBoost on the GPU is the fastest booster (about 24 to 28 s), then LightGBM (60 to 80 s), CatBoost on the GPU, random forest (about 280 to 306 s), AdaBoost and scikit-learn Gradient Boosting (700 to 1,060 s on only 400k rows).

---

## 9. Extra analysis (6 marks; development data only, `results/ablation/`, `results/analysis/`)

All use LightGBM (the best tuned model) unless stated, seed 0, the same folds.

### A. Feature-group ablation (why T-6 h is so much harder than T-30)

| Condition | T30 ROC-AUC (full model 0.8528) | T360 ROC-AUC (full model 0.7309) |
| --- | --- | --- |
| drop schedule | 0.8134 (-0.039) | 0.6390 (**-0.092**) |
| drop aircraft | 0.7512 (**-0.102**) | 0.7301 (-0.001) |
| drop airport load | 0.8487 (-0.004) | 0.7255 (-0.005) |
| drop weather | 0.8520 (-0.001) | 0.7229 (-0.008) |
| schedule alone | 0.7103 | 0.7104 |
| aircraft alone | 0.7795 | **0.5315** |
| airport load alone | 0.6680 | 0.6051 |
| weather alone | 0.5913 | 0.5923 |

At T30 the aircraft group (previous-leg landing and delay) is the most important by far; at T360 it contributes nothing, because the previous flight has usually not landed yet (80.5% of `prev_arr_delay_T` is missing), and the schedule features carry the signal. Weather adds little at either checkpoint.

### B. Calibration (top 3 models; isotonic and Platt fitted inside the training fold on the latest 15% of the training rows)

The boosted models are already well calibrated. Both calibrators lower the expected calibration error (ECE): T30 about 0.013 to 0.007/0.008; T360 about 0.033 to 0.022. Brier improves by about 0.0002 (T30) and 0.001 (T360). Platt keeps the ranking unchanged; isotonic lowers PR-AUC slightly. The reliability curves of raw, isotonic and Platt predictions almost overlap on the plot (`calibration_T30.png`). The calibration experiment trains on the earliest 85% of each training fold, so its ROC-AUC (about 0.8497) is a little below the CV table.

### C. Explainability (SHAP on 50,000 validation rows of fold 11)

- T30 top features by mean |SHAP|: `prev_arr_delay_T` 0.479, `prev_landed_by_T` 0.437, `turn_slack_min` 0.203, `origin_late_rate_120` 0.154, `AIRLINE` 0.144, `origin_mean_delay_120` 0.135, `DESTINATION_AIRPORT` 0.131, `MONTH` 0.126.
- T360 top features: `dep_hour` 0.279, `MONTH` 0.265, `turn_slack_min` 0.265, `AIRLINE` 0.153, `DESTINATION_AIRPORT` 0.113, `ORIGIN_AIRPORT` 0.110, `origin_mean_delay_120` 0.106, `origin_late_rate_120` 0.100.
- Dependence plots (`shap_dependence_*.png`): a previous-leg arrival delay beyond about 0 to 30 minutes pushes the prediction up sharply and then plateaus; `origin_late_rate_120` is roughly monotone increasing; departure hour raises risk through the afternoon and evening.

### D. Decision threshold (pooled validation folds, LightGBM)

| Checkpoint | Operating point | Precision | Recall | F1 | Flagged share |
| --- | --- | --- | --- | --- | --- |
| T30 | max F1 (threshold 0.35) | 0.738 | 0.584 | 0.652 | 13.8% |
| T30 | top 5% of flights | 0.929 | 0.280 | 0.427 | 5% |
| T30 | top 10% of flights | 0.809 | 0.480 | 0.596 | 10% |
| T360 | max F1 (threshold 0.25) | 0.382 | 0.494 | 0.431 | 22.6% |
| T360 | top 5% of flights | 0.609 | 0.179 | 0.275 | 5% |
| T360 | top 10% of flights | 0.485 | 0.284 | 0.354 | 10% |

### E. Time drift (expanding window vs last 90 days only)

Training on all earlier data beats training on the last 90 days only in every fold at both checkpoints. The advantage is small: T30 0.0011 to 0.0043 ROC-AUC across the folds; T360 0.0015 to 0.0111 (largest in November). Older data helps.

### F. PCA sweep (`pca_logreg`, seed 0, five folds)

| Variance kept | Components | T30 ROC-AUC | T360 ROC-AUC |
| --- | --- | --- | --- |
| 0.80 | 19 / 18 | 0.8097 | 0.6118 |
| 0.90 | 25 / 24 | 0.8095 | 0.6245 |
| 0.95 | 32 / 31 | 0.8104 | 0.6366 |
| 0.99 | 54 / 54 | 0.8111 | 0.6403 |

More variance is better, and even 99% does not beat logistic regression without PCA (0.8131 and 0.6465). The effect of PCA is much larger at T360.

### G. Error analysis (LightGBM, pooled folds)

- By hour: ROC-AUC is lowest early in the morning (05:00: 0.627 at T30, 0.620 at T360; 06:00: 0.681 and 0.662) and highest in the evening (about 0.88 at 18:00 to 21:00 at T30; 0.75 at 21:00 at T360).
- By airline (groups with enough flights): T30 lowest AS 0.808, MQ 0.832 (HA 0.676 on only 2,172 flights); highest WN 0.888, F9 0.887. T360 lowest HA 0.594, F9 0.685, AS 0.687; best WN 0.760.
- By origin: T30 worst MIA 0.807, DTW 0.822, DFW 0.822; best LGA 0.902, LAS 0.888, MCO 0.888. T360 worst DTW 0.700, MIA 0.7005, MSP 0.714; best EWR 0.763, MDW 0.762, MCO 0.761.
- Predicted probabilities track the observed LATE rate closely within each group (for example mean predicted 0.1086 vs actual 0.1099 for AS at T30).

### H. Class imbalance (class weights balanced vs none, tuned parameters)

Balanced class weights do not improve ranking: ROC-AUC is unchanged (LightGBM T30 0.8526 vs 0.8528) and PR-AUC is slightly lower (0.6979 vs 0.6994). They damage calibration: LightGBM T30 ECE goes from 0.008 to 0.159, Brier from 0.0837 to 0.1152, and the mean predicted probability rises to 0.33 against a base rate of 0.17 (logistic regression: ECE 0.014 to 0.194). At T360 the effect is the same (LightGBM ECE 0.020 to 0.225). Logistic regression does gain slightly in ROC-AUC with balanced weights at T30 (0.8155 vs 0.8131) while PR-AUC drops (0.6258 vs 0.6310). Not using class weights is the better choice when probabilities matter.

---

## 10. Final test results (Dec 8 to 31 2015; scored once; `results/final/`)

Test flights: 230,302 (T30) and 230,304 (T360); test LATE rate 0.2403. Models were trained on all development rows (up to Dec 6) with the tuned parameters, 3 seeds (majority once). 95% confidence intervals come from 1,000 bootstrap resamples of the test flights, the same resamples for every model, applied to the metric averaged over the 3 seeds.

T30:

| Test rank | Model | ROC-AUC [95% CI] | PR-AUC | PR-lift | Brier | CV ROC-AUC | CV rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | lightgbm | 0.8736 [0.8717, 0.8755] | 0.7795 | 3.24 | 0.1011 | 0.8528 | 1 |
| 2 | xgboost | 0.8735 [0.8716, 0.8754] | 0.7793 | 3.24 | 0.1013 | 0.8521 | 3 |
| 3 | catboost | 0.8728 [0.8710, 0.8747] | 0.7781 | 3.24 | 0.1016 | 0.8522 | 2 |
| 4 | random_forest | 0.8669 [0.8650, 0.8688] | 0.7679 | 3.20 | 0.1036 | 0.8432 | 5 |
| 5 | gradient_boosting | 0.8664 [0.8645, 0.8683] | 0.7680 | 3.20 | 0.1039 | 0.8441 | 4 |
| 6 | adaboost | 0.8584 [0.8564, 0.8604] | 0.7536 | 3.14 | 0.1635 | 0.8359 | 6 |
| 7 | decision_tree | 0.8576 [0.8555, 0.8596] | 0.7536 | 3.14 | 0.1057 | 0.8334 | 7 |
| 8 | logreg | 0.8380 [0.8357, 0.8401] | 0.7242 | 3.01 | 0.1125 | 0.8131 | 8 |
| 9 | pca_logreg | 0.8362 [0.8338, 0.8383] | 0.7215 | 3.00 | 0.1128 | 0.8111 | 9 |
| 10 | majority | 0.5000 | 0.2403 | 1.00 | 0.1847 | 0.5000 | 10 |

T360:

| Test rank | Model | ROC-AUC [95% CI] | PR-AUC | PR-lift | Brier | CV ROC-AUC | CV rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | lightgbm | 0.7469 [0.7446, 0.7494] | 0.5309 | 2.21 | 0.1558 | 0.7308 | 1 |
| 2 | xgboost | 0.7467 [0.7444, 0.7491] | 0.5310 | 2.21 | 0.1561 | 0.7299 | 2 |
| 3 | catboost | 0.7411 [0.7389, 0.7434] | 0.5246 | 2.18 | 0.1581 | 0.7245 | 3 |
| 4 | random_forest | 0.7312 [0.7289, 0.7336] | 0.5111 | 2.13 | 0.1580 | 0.7166 | 4 |
| 5 | gradient_boosting | 0.7299 [0.7275, 0.7323] | 0.5114 | 2.13 | 0.1589 | 0.7160 | 5 |
| 6 | adaboost | 0.7211 [0.7189, 0.7234] | 0.4938 | 2.06 | 0.1766 | 0.7071 | 6 |
| 7 | decision_tree | 0.7019 [0.6992, 0.7045] | 0.4776 | 1.99 | 0.1634 | 0.6922 | 7 |
| 8 | logreg | 0.6477 [0.6452, 0.6501] | 0.3825 | 1.59 | 0.1774 | 0.6465 | 8 |
| 9 | pca_logreg | 0.6424 [0.6398, 0.6450] | 0.3753 | 1.56 | 0.1781 | 0.6403 | 9 |
| 10 | majority | 0.5000 | 0.2403 | 1.00 | 0.1847 | 0.5000 | 10 |

How to read them:

- **The model ranking carries over from CV to test.** LightGBM is first at both checkpoints. The only differences are swaps between very close models (XGBoost and CatBoost at T30; random forest and Gradient Boosting at T30). The top two are within 0.0001 to 0.0002 ROC-AUC with almost fully overlapping confidence intervals, so LightGBM is not shown to be better than XGBoost on the test set.
- **ROC-AUC and PR-AUC are higher on test than in CV** (LightGBM T30 0.8736 vs 0.8528, PR-AUC 0.7795 vs 0.6994) and **PR-lift is lower** (3.24 vs 4.18) because the test LATE rate (24.0%) is higher than the validation months (13% to 23%). PR-AUC rises with the base rate, so the comparison should use PR-lift, as the handbook says. Possible reasons for the higher test ROC-AUC are the larger training set (all development data to Dec 6) and December's seasonal pattern **(hypothesis, not tested)**.
- **The T30 to T360 gap** is about 0.127 ROC-AUC on test, matching the CV gap (about 0.122) and explained by the ablation.
- **PCA still hurts logistic regression**, and AdaBoost still shows poor probability calibration.

---

## 11. Answers to the handbook's viva questions (summary from the evidence above)

- **Why time-only splits?** Flights on the same day, airport and aircraft are strongly correlated; a random split would put near-identical flights in train and validation and reward memorising, so the rolling forward split with a gap day mimics real deployment. The gap day stops training rows from sitting right next to the first validation or test rows.
- **How is "nothing after T" guaranteed?** Previous-leg features exist only if the previous leg had landed by T (flag + NaN); airport-load features count only flights that actually departed at or before T; weather is a backward-only join with its age recorded; the feature whitelist plus assertions reject forbidden columns; the brute-force recomputation test passed.
- **Why cross-fitted target encoding and training-fold categories?** To stop a row's own label or validation-only categories influencing its features.
- **Why tune on June?** So the reported July to November folds are never used to choose settings.
- **Why report PR-AUC and PR-lift?** The label is imbalanced and the base rate changes by month and in the test period.
- **Why is T-6 h so much worse?** Ablation: the previous-leg information, the strongest T30 signal, is mostly unavailable six hours ahead, and airport load is less current.
- **Why do boosted trees beat logistic regression?** Interactions and non-linearities (the gap doubles from about 0.04 at T30 to about 0.08 at T360), for example the sharp effect of a previous-leg delay.
- **What does PCA do to logistic regression?** It compresses the 82 input columns to about 53 components (99% variance) and slightly lowers every metric; the sweep shows monotone improvement with more variance kept.
- **Why is the test PR-AUC different from CV?** The test LATE rate is higher (24.0% vs 13% to 23%).

---

## 12. Limitations and honest caveats

- **One year of data (2015) and 25 airports.** No multi-year seasonality; the test period is December (holiday peak) and has a higher LATE rate than every validation month. No cancellation, crew or aircraft-maintenance data. Weather has a 3-hour tolerance and the IEM archive has little quality control.
- **Time-zone mapping** is by state plus overrides, validated on January only; 11 rows with ambiguous daylight-saving times were dropped. Flights that left before T (281 at T30) are dropped, which slightly conditions the sample.
- **The data-preparation phase was not re-run or re-audited here.** Its evidence folder (`results/prep/`) is not in this repository, so the preparation facts in section 2 come from the README, handbook, plan and the manifests. `verify_freeze.py` confirms the frozen files are byte-identical to the checksums.
- **Fit times are inflated** (parallel runs) and not comparable across models that ran under different load; XGBoost and CatBoost used the GPU, all others the CPU.
- **Tuning** found small gains; with parallel trials the exact parameter search is not strictly reproducible; budgets were equal (40 trials) but the slow models were tuned on their 400k/1M subsamples.
- **CatBoost T360 tuning did not transfer** (tuned CV is 0.0019 lower than default).
- **Multiple comparisons and dependence:** the Wilcoxon p-values (6.1e-5) treat 15 fold-seed pairs as independent, which they are not.
- **Analyses B to H use seed 0 only** (calibration and several others also use LightGBM only), so they have no seed variation.
- **Restarts:** the final run had two restarts caused by CPU and GPU resource problems (section 6.7). Only unfinished fits were retrained; no result was altered.
- **Not done:** Step 8 (the written PDF report and viva preparation), `docs/HARDWARE.md`, clean re-timing of fit times on an idle machine, optional sensitivity runs with a 30-minute threshold. The stray folder `results/gpu_test/` predates this work and is not used in any reported result.

---

## 13. Reproducibility

Hardware used for all modelling: Intel Core i9-12900K (reported by the system as 24 CPUs), 62 GB RAM, NVIDIA GeForce RTX 5060 Ti (16 GB), driver 620.70.06. Software (`.venv312`): Python 3.12.16, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, Optuna 5.1.0, pandas 2.3.3, numpy 2.1.3, SHAP 0.54.1, SciPy 1.18.1. Data preparation used Python 3.13.18 with pandas 2.3.3, numpy 2.1.3 and scikit-learn 1.6.1.

Key commands (from the repo root, `Flight_Departure_Delay_Prediction/`):

```
python verify_freeze.py                         # frozen data intact
python -m pytest -q                             # 17 tests
python run_cv.py --models majority logreg       # cross-validation (resumable)
python tune.py --models lightgbm --checkpoints T30      # Optuna on June
./run_step4.sh launch && ./run_step4.sh merge   # tuned CV, both checkpoints
python analysis/benchmark_report.py             # benchmark tables and charts
./run_step5.sh launch                           # analyses A to H
python run_final.py --confirm                   # the single test run (do not repeat)
```

Output map: `results/cv/` (all CV runs and `summary.csv`), `results/tuning/`, `results/benchmark/`, `results/ablation/`, `results/analysis/`, `results/eda/`, `results/final/` (test results, 56 saved prediction files, choices files), `logs/` (baselines, tuning, step 4, 5, 7 and test logs), `configs/modelling.json` (every setting), `configs/best_params_T30.json` and `best_params_T360.json` (tuned parameters).

The saved test predictions are NumPy arrays (`results/final/preds/<checkpoint>_<model>_<seed>.npy`), one probability per test flight in the order of the test rows of `load(checkpoint, final=True)` (rows with `split == "test"`).
