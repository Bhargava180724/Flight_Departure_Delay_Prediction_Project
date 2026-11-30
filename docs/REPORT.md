# Predicting Flight Departure Delays Before Takeoff

*Machine learning course project, Topic 2. Code, results and logs: https://github.com/Aakash-cloud1/Flight_Departure_Delay_Prediction*

---

## 1. Problem description

Anyone who has waited at a gate knows the feeling: the board says on time, and then it quietly isn't. This project asks whether a computer can see that coming. For a single scheduled flight, and using only what is known at a chosen moment before departure, we predict whether the flight will leave the gate **at least 15 minutes late**. We call that outcome `LATE`. Fifteen minutes is a common cut-off in aviation statistics, and it is the one the project brief asks for.

We ask the question at two moments, because the answer changes a lot with how far ahead you look:

- **T-30 minutes**, when the aircraft is usually already at the airport and the previous flight has often landed.
- **T-6 hours**, when most of that is still unknown.

The main rule of the whole project is what we call the checkpoint rule. A prediction made at time T may use the published schedule, static facts (the airline, the route, the distance), and anything that has actually been observed at or before T. It may not use anything about this flight's own departure, taxi time, arrival or delay causes, and it may not use any statistic computed from data after T or from the test period. Almost every design decision below comes back to this rule, because a model that quietly peeks at the future looks brilliant on paper and is useless in practice.

So the exact thing we solve is a binary classification problem. For every flight in the 25 busiest US origin airports, and for each of the two checkpoints, the model outputs the probability that the flight will be late. We then compare ten models, tune them fairly, test the best settings on data the models never saw, and try to explain what drives delays and why predicting six hours ahead is so much harder than half an hour ahead.

## 2. Dataset citations and team details

**Flight data.** US Department of Transportation, Bureau of Transportation Statistics (BTS), *Airline On-Time Performance Data*, calendar year 2015. We obtained it through a Kaggle copy, `aakashattuluri/ml-fddp-data`, which contains `flights.csv` (5,819,079 flights, 31 columns), `airports.csv` (322 airports) and `airlines.csv` (14 carriers). The original source is the BTS and not Kaggle.

**Weather data.** Iowa Environmental Mesonet (IEM), ASOS/METAR archive of airport weather observations, https://mesonet.agron.iastate.edu/request/download.phtml. We downloaded it with a script on 26 November 2026 for the 25 airports we model, covering 30 December 2014 to 2 January 2016 (UTC). The fields are temperature, dew point, relative humidity, wind direction, wind speed, gust, visibility, precipitation in the last hour and sky cover.

*Licence: [state the licence terms of the BTS data and of the IEM archive here before submitting].*

**Team.**

| Name | Roll number | What they did |
| --- | --- | --- |
| [name] | [roll number] | [for example: data preparation and freeze] |
| [name] | [roll number] | [for example: modelling framework and cross-validation] |
| [name] | [roll number] | [for example: tuning and extra analysis] |
| [name] | [roll number] | [for example: report and viva preparation] |

## 3. Approach

### 3.1 The pipeline in a few sentences

We turned the raw yearly file into a clean table with one row per flight and checkpoint. That meant putting every time on a single clock (UTC), building the label, building features that respect the checkpoint rule, attaching weather, and tagging each row as development, gap or test by date. The result was frozen: five files with checksums, and no later step is allowed to change them. Models are then trained and scored by a separate piece of code that only reads those files. Anything a model has to learn from the data (averages used to fill gaps, scaling, category encodings, PCA) is learned inside each training fold and never from validation or test rows.

### 3.2 How we split time

We never split at random. Flights on the same day, at the same airport and on the same aircraft are closely related, so a random split would put almost identical flights on both sides and reward memorising. Instead:

- **Development data:** 1 January to 6 December 2015.
- **Gap:** 7 December, left out entirely, so training rows never sit right next to the first test day.
- **Test data:** 8 December to 31 December 2015 (starting 2015-12-08 00:00 UTC), used once at the very end: 230,302 flights at T-30 and 230,304 at T-6 h.
- **Validation:** five rolling folds. Each validates on one month (July, August, September, October, November) and trains on every development flight before that month, minus a one-day gap.
- **Tuning fold:** June, kept separate. Settings are chosen on June and then judged on July to November, months the tuning never saw.

### 3.3 The models

| Model | What it is, in plain words |
| --- | --- |
| Majority baseline | Always predicts the overall late rate. It cannot rank flights, so its ROC-AUC is exactly 0.5. Everything must beat this. |
| Logistic regression | A weighted sum of the features turned into a probability. Simple and fast. |
| PCA + logistic regression | The same, after squeezing the features into fewer combined components with Principal Component Analysis. This is the "with PCA" side of the required comparison. |
| Decision tree | A flowchart of yes/no questions about the features. |
| Random forest | Hundreds of decision trees trained on random slices of the data, averaged. |
| AdaBoost | Many small trees built one after another, each one concentrating on the flights the previous ones got wrong. |
| Gradient boosting (scikit-learn) | Trees built one after another, each correcting the errors of the sum so far. |
| XGBoost | A fast, heavily engineered version of gradient boosting. |
| LightGBM | Another fast gradient boosting library, which grows trees leaf by leaf. |
| CatBoost | Gradient boosting that handles text categories (airline, airport) in a special way, designed to avoid leaking the label. |

### 3.4 Standard procedures we followed

- **Rolling-origin (forward-chaining) validation** over five months, three random seeds per model, results as mean ± standard deviation.
- **Hyper-parameter tuning with Optuna**, using its Tree-structured Parzen Estimator (TPE) sampler, 40 trials per model and checkpoint on the June fold.
- **Paired comparison** of the top two models on identical folds and seeds, with a Wilcoxon signed-rank test.
- **Calibration, SHAP explanations, feature-group ablation and threshold analysis** for the extra analysis.
- **One bootstrap** (1,000 resamples of the test flights) to put 95% confidence intervals on the final test scores.

### 3.5 How the final predictions are judged

The final models are trained on all development data with their tuned settings and scored once on the test period. We report ROC-AUC and PR-AUC (both required), plus PR-lift and the Brier score, and we also compare the test ranking of the models with their cross-validation ranking. The test result is not allowed to change any model, parameter or feature, and the code refuses to score the test period a second time.

## 4. Data preprocessing

### 4.1 A first look at the data (EDA)

Before deciding anything we looked at the 3.3 million development flights. The pictures are in `results/eda/`. The main findings:

- **Delays follow the calendar.** The late rate was highest in June (0.255) and February (0.238), and much lower in September (0.136) and October (0.132). December 1 to 6 was 0.144. Overall it was 0.194 on the development data and 0.240 in the test period.
- **Delays build up through the day.** Only 6% of flights leaving at 5 a.m. were late, rising to about 28% at 6 to 8 p.m.
- **Airlines and airports differ.** NK (0.282) and UA (0.246) were late most often, HA (0.077) and AS (0.112) least. Among airports, SLC (0.118) and MSP (0.144) were the most punctual, BWI (0.239) and MDW (0.235) the least.
- **The previous flight matters most.** When the aircraft's previous leg had not landed by 30 minutes before departure, the flight was late 79% of the time. When the previous leg had landed early the late rate was around 8%.
- **Weather matters a little.** The late rate rises with wind, gusts and rain and falls as visibility improves.
- **Missing values are informative.** `prev_arr_delay_T` is missing for 12% of flights at T-30 but for 80% at T-6 h, which already hints at why the longer horizon is harder.

![Late rate by month, day, hour, airline and airport](../results/eda/late_rate_by_group.png)

![Late rate against the previous flight's delay](../results/eda/late_rate_vs_prev_delay.png)

### 4.2 Decisions we made to refine the data

| Decision | What we did and why |
| --- | --- |
| Label | `LATE` = departure delay of 15 minutes or more. |
| Cancelled flights | Dropped, as the brief requires. They stay in the working table until the schedule features are computed, because at time T nobody knew yet which flights would be cancelled. |
| Diverted flights | Kept. They did depart, so their label is valid. |
| Times | The raw times are local HHMM numbers with a midnight wrap and no time-zone column. We built real timestamps, gave each airport a time zone (by state, with overrides for 24 airports in states that span two zones), and converted everything to UTC. The zones were checked against scheduled flight times in January. One check caught South Bend (SBN) being wrongly put in Central time. |
| October airport codes | October stores airports as numbers instead of codes (about 486,000 rows). We recovered the codes by matching the same flights in September and November and taking a majority vote of at least 0.8. 2,473 rows could not be matched and were dropped. |
| Airport subset | The 25 busiest origin airports, which is about 63% of operated flights and keeps the weather download and the compute manageable. |
| Weather join | For each flight we take the latest observation at or before T, never later, and accept it only if it is at most 3 hours old. We also keep the age of the observation as a feature. Eleven rows fell on daylight-saving boundaries where the local time is ambiguous, and they were dropped. |
| Flights that left before T | Dropped, because they could not have been predicted at T. This was 281 flights at T-30 and none at T-6 h. |
| Outcome-like columns | Taxi time, wheels-off, air time, the flight's own arrival fields, cancellation reason and the five delay-cause columns are never inputs. The delay-cause columns are filled only for late arrivals, so even their missingness would give the answer away. |
| Test period | We fixed the test start at 8 December, with 7 December as the buffer. A drawback is that December is not a typical month (holiday travel, winter weather), and its late rate is higher than any validation month. |

The row counts through the cleaning were: 5,816,595 flights at the start, 5,726,724 after dropping cancellations, and 3,584,609 (T-30) and 3,584,630 (T-6 h) after restricting to the 25 airports. These split into 3,344,229 and 3,344,247 development flights, 10,078 and 10,079 gap flights, and 230,302 and 230,304 test flights.

### 4.3 Feature selection

We did not run a statistical feature-selection step. We chose features by one question: *can this value be known at time T?* That left 25 features in four groups, which we later tested one group at a time:

| Group | Features | In plain words |
| --- | --- | --- |
| Schedule (10) | hour of day, day of week, month, airline, origin, destination, distance, scheduled flight time, number of scheduled departures at the origin in that hour, scheduled turnaround time | What the published timetable already says |
| Aircraft (2) | whether the aircraft's previous flight had landed by T, and how late it arrived | The delay carried over from the aircraft's last trip |
| Airport load (3) | departures in the last two hours at the origin, share of them that were late, their average delay | How the airport is coping right now |
| Weather (10) | temperature, dew point, humidity, wind direction and speed, gust, visibility, rain, sky cover, age of the observation | The latest weather report |

We also checked each feature alone with a small tree. The strongest single feature reached only about 0.73 ROC-AUC, so no single column gives the label away. The full column audit, with every column's type and the reason it is allowed or excluded, is in Appendix A.

### 4.4 Preprocessing that models need (always inside the training fold)

Different models need different input, so each gets its own version. All of them are fitted on the training rows only, as the first step of a pipeline.

- **Linear models:** gaps in numbers are filled with the training median, with an extra "was missing" flag column; numbers are standardised; airline, origin and sky cover are one-hot encoded (rare categories under 100 rows are pooled); and the destination airport, which has too many values for one-hot, is **target-encoded with cross-fitting** over five folds, so a row never sees its own label. This gives 82 input columns.
- **Tree models (decision tree, random forest, AdaBoost, scikit-learn gradient boosting):** the same, without scaling, and with ordinal codes in place of one-hot.
- **XGBoost and LightGBM:** no filling at all, since they handle gaps themselves. Categories become pandas categories with the list learned on the training fold. Values never seen in training become "missing".
- **CatBoost:** categories are passed as text, and CatBoost does its own encoding.
- **Majority baseline:** no preprocessing.

## 5. Model evaluations on untuned data

### 5.1 How the code is organised

Everything lives in one repository, and every setting comes from one file, `configs/modelling.json`, so nothing is typed into the code. The modelling code reads only the frozen files.

| File | Job |
| --- | --- |
| `src/model/data.py` | Loads the frozen files, checks their checksums, returns development rows only (test rows only for the final run) |
| `src/model/folds.py` | Builds the five rolling folds and the separate June tuning fold |
| `src/model/preprocess.py` | The preprocessing described above |
| `src/model/models.py` | Builds each of the ten models as a pipeline of preprocessing and classifier |
| `src/model/metrics.py` | ROC-AUC, PR-AUC, PR-lift, Brier score and the summary tables |
| `run_cv.py` | Runs every model × checkpoint × fold × seed, saves after each fit, and skips what is already finished |
| `tune.py` | Hyper-parameter search with Optuna |
| `run_final.py` | The single test run |
| `analysis/` and `run_ablation.py` | EDA, benchmark report and the extra analyses |

Training and testing work like this. For each validation month, the code takes all development flights before it (minus one day), fits the pipeline, predicts the probability for every flight in the validation month, and computes the metrics. It does that for three seeds and five months, so each model has 15 scores per checkpoint. A run that is already in the results file is skipped, so a long job can be stopped and restarted. That is a convenience, not caching: if a setting changes, the run is repeated.

We started by running 11 automated tests. They check things like "no test or gap row ever appears in development data", "validation months always come after their training data", "preprocessing learns its categories from training rows only", and "the majority baseline scores exactly 0.5". We added six more later, for 17 in total.

Two models run on the GPU (XGBoost and CatBoost). The others have no GPU version in scikit-learn or are fast enough on the CPU, so they use the CPU. AdaBoost and gradient boosting train on a 400,000-row sample, and random forest on a 1,000,000-row sample, because they are single-threaded and a single fit on millions of rows takes hours. The full validation month is always scored.

### 5.2 Results with default settings

The "default" settings are a reasonable first guess for each model, written in the config. Mean ± standard deviation over 5 folds (and 3 seeds where available). The column on the right is the number of scored runs per checkpoint.

| Model | T-30 ROC-AUC | T-30 PR-AUC | T-6 h ROC-AUC | T-6 h PR-AUC | Runs (T-30 / T-6 h) |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 0.8515 ± 0.0106 | 0.6977 ± 0.0503 | 0.7287 ± 0.0086 | 0.4250 ± 0.0588 | 15 / 15 |
| CatBoost | 0.8511 ± 0.0115 | 0.6959 ± 0.0541 | 0.7264 ± 0.0092 | 0.4199 ± 0.0635 | 5 / 5 |
| XGBoost | 0.8505 ± 0.0106 | 0.6959 ± 0.0502 | 0.7279 ± 0.0086 | 0.4244 ± 0.0586 | 15 / 15 |
| Gradient boosting (scikit-learn) | 0.8417 ± 0.0123 | 0.6809 ± 0.0566 | 0.7150 ± 0.0106 | 0.4073 ± 0.0649 | 5 / 5 |
| Random forest | 0.8413 ± 0.0116 | 0.6768 ± 0.0563 | 0.7138 ± 0.0119 | 0.4048 ± 0.0681 | 5 / 5 |
| AdaBoost | 0.8316 ± 0.0118 | 0.6560 ± 0.0582 | 0.7032 ± 0.0105 | 0.3922 ± 0.0634 | 5 / 5 |
| Decision tree | 0.8291 ± 0.0121 | 0.6626 ± 0.0562 | 0.6869 ± 0.0162 | 0.3757 ± 0.0660 | 5 / 5 |
| Logistic regression | 0.8129 ± 0.0131 | 0.6311 ± 0.0576 | 0.6464 ± 0.0161 | 0.2723 ± 0.0671 | 15 / 15 |
| PCA + logistic regression | 0.8104 ± 0.0122 | 0.6194 ± 0.0608 | 0.6366 ± 0.0144 | 0.2606 ± 0.0709 | 5 / 5 |
| Majority baseline | 0.5000 ± 0.0000 | 0.1731 ± 0.0444 | 0.5000 ± 0.0000 | 0.1731 ± 0.0444 | 5 / 5 |

Majority scores exactly 0.5 ROC-AUC, and its PR-AUC (0.173) equals the average late rate, as it should. Boosted trees are clearly ahead of logistic regression, and the gap doubles when we move from 30 minutes to 6 hours ahead.

## 6. Hyper-parameter tuning

### 6.1 Why we tune

A model has settings that are not learned from data, like the number of trees, how fast each tree corrects the last one, or how deep a tree may grow. The defaults are a guess. Tuning means trying many combinations and keeping the best one. We expected modest gains, because well-known boosting libraries already ship with sensible defaults. What we really wanted was a fair benchmark: no model should lose just because its defaults happened to be a poor fit for this data.

### 6.2 Exactly what we did

1. **A separate tuning month.** Tuning used only June: train on January to May, validate on June. July to November, the months we report, were never seen during tuning, so the reported scores are not flattered by it.
2. **Search ranges** for each model (for example, LightGBM: 200 to 1,500 trees, learning rate 0.01 to 0.2, 31 to 511 leaves). These were fixed in advance in the config.
3. **Optuna with TPE.** Instead of trying random combinations, the TPE sampler learns from earlier trials which regions look promising and proposes those next. The sampler seed was fixed.
4. **The same budget for everyone.** 40 trials for every model and checkpoint, so 18 separate searches (nine models; the majority baseline has nothing to tune).
5. **The goal.** Maximise ROC-AUC on June. We chose ROC-AUC because it does not depend on the late rate, which is very different in June (about 25%) and in later months. PR-AUC and other metrics were stored for every trial.
6. **A fair starting point.** For each model we also scored the untuned settings on June, so every gain can be read directly.
7. **Slow models** were tuned on the same 400,000 or 1,000,000-row samples they are benchmarked on.
8. **Saving.** The best settings were written to `configs/best_params_T30.json` and `best_params_T360.json`, and every trial to `results/tuning/`.

Two practical things went wrong, and we want to be upfront about them. First, LightGBM and random forest stalled when too many multi-threaded jobs shared the 24 processor cores, so we capped their threads and restarted. Second, to use idle cores, we later ran several trials of the slow single-threaded models (AdaBoost and gradient boosting) at once. Finished trials were kept and every model still has exactly 40 completed trials, but the order in which the sampler saw results is no longer strictly repeatable.

### 6.3 What tuning did on the June fold

| Model | T-30 untuned | T-30 tuned | Gain | T-6 h untuned | T-6 h tuned | Gain |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.8654 | 0.8673 | +0.0019 | 0.7422 | 0.7464 | +0.0042 |
| CatBoost | 0.8660 | 0.8671 | +0.0012 | 0.7380 | 0.7424 | +0.0043 |
| XGBoost | 0.8645 | 0.8669 | +0.0024 | 0.7421 | 0.7466 | +0.0045 |
| Gradient boosting (scikit-learn) | 0.8568 | 0.8598 | +0.0029 | 0.7289 | 0.7338 | +0.0049 |
| Random forest | 0.8560 | 0.8585 | +0.0025 | 0.7299 | 0.7339 | +0.0040 |
| AdaBoost | 0.8492 | 0.8538 | +0.0046 | 0.7206 | 0.7263 | +0.0057 |
| Decision tree | 0.8435 | 0.8477 | +0.0043 | 0.7087 | 0.7139 | +0.0052 |
| Logistic regression | 0.8337 | 0.8338 | +0.0001 | 0.6587 | 0.6617 | +0.0030 |
| PCA + logistic regression | 0.8268 | 0.8321 | +0.0052 | 0.6460 | 0.6616 | +0.0156 |

Every model's best June score beat its untuned score, which was our sanity check. The gains are small for the strongest models and larger for the weaker ones (the decision tree and PCA + logistic regression gained most).

## 7. Model evaluations on tuned data

### 7.1 The final benchmark

Every model was run again with its tuned settings on the five validation months, three seeds each (15 scored runs per model and checkpoint). Mean ± standard deviation:

**T-30:**

| Model | ROC-AUC | PR-AUC | PR-lift | Brier score | Runs |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 0.8528 ± 0.0107 | 0.6994 ± 0.0503 | 4.1850 ± 0.6562 | 0.0837 ± 0.0117 | 15 |
| CatBoost | 0.8522 ± 0.0108 | 0.6978 ± 0.0501 | 4.1758 ± 0.6554 | 0.0839 ± 0.0118 | 15 |
| XGBoost | 0.8521 ± 0.0107 | 0.6985 ± 0.0501 | 4.1801 ± 0.6563 | 0.0839 ± 0.0117 | 15 |
| Gradient boosting (scikit-learn) | 0.8441 ± 0.0113 | 0.6857 ± 0.0519 | 4.0998 ± 0.6292 | 0.0858 ± 0.0121 | 15 |
| Random forest | 0.8432 ± 0.0113 | 0.6851 ± 0.0512 | 4.0970 ± 0.6327 | 0.0859 ± 0.0121 | 15 |
| AdaBoost | 0.8359 ± 0.0116 | 0.6702 ± 0.0524 | 4.0054 ± 0.6062 | 0.1581 ± 0.0118 | 15 |
| Decision tree | 0.8334 ± 0.0116 | 0.6702 ± 0.0519 | 4.0057 ± 0.6081 | 0.0876 ± 0.0126 | 15 |
| Logistic regression | 0.8131 ± 0.0130 | 0.6310 ± 0.0575 | 3.7607 ± 0.5244 | 0.0923 ± 0.0133 | 15 |
| PCA + logistic regression | 0.8111 ± 0.0131 | 0.6281 ± 0.0576 | 3.7428 ± 0.5197 | 0.0926 ± 0.0134 | 15 |
| Majority baseline | 0.5000 ± 0.0000 | 0.1731 ± 0.0444 | 1.0000 ± 0.0000 | 0.1443 ± 0.0258 | 5 |

**T-6 h:**

| Model | ROC-AUC | PR-AUC | PR-lift | Brier score | Runs |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 0.7308 ± 0.0087 | 0.4274 ± 0.0597 | 2.5209 ± 0.2364 | 0.1227 ± 0.0202 | 15 |
| XGBoost | 0.7299 ± 0.0088 | 0.4269 ± 0.0598 | 2.5177 ± 0.2350 | 0.1227 ± 0.0201 | 15 |
| CatBoost | 0.7245 ± 0.0095 | 0.4184 ± 0.0609 | 2.4649 ± 0.2180 | 0.1238 ± 0.0200 | 15 |
| Random forest | 0.7166 ± 0.0111 | 0.4092 ± 0.0620 | 2.4077 ± 0.1991 | 0.1245 ± 0.0202 | 15 |
| Gradient boosting (scikit-learn) | 0.7160 ± 0.0099 | 0.4093 ± 0.0611 | 2.4095 ± 0.2046 | 0.1246 ± 0.0204 | 15 |
| AdaBoost | 0.7071 ± 0.0105 | 0.3956 ± 0.0605 | 2.3273 ± 0.1907 | 0.1614 ± 0.0172 | 15 |
| Decision tree | 0.6922 ± 0.0149 | 0.3806 ± 0.0612 | 2.2353 ± 0.1692 | 0.1279 ± 0.0210 | 15 |
| Logistic regression | 0.6465 ± 0.0161 | 0.2724 ± 0.0673 | 1.5703 ± 0.0326 | 0.1393 ± 0.0197 | 15 |
| PCA + logistic regression | 0.6403 ± 0.0148 | 0.2665 ± 0.0668 | 1.5356 ± 0.0340 | 0.1393 ± 0.0203 | 15 |
| Majority baseline | 0.5000 ± 0.0000 | 0.1731 ± 0.0444 | 1.0000 ± 0.0000 | 0.1443 ± 0.0258 | 5 |

### 7.2 What changed compared with the untuned runs

Comparing like with like (same folds, seed 0):

| Model | T-30 untuned | T-30 tuned | Change | T-6 h untuned | T-6 h tuned | Change |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.8515 | 0.8528 | +0.0013 | 0.7286 | 0.7309 | +0.0022 |
| CatBoost | 0.8511 | 0.8523 | +0.0011 | 0.7264 | 0.7244 | -0.0020 |
| XGBoost | 0.8504 | 0.8521 | +0.0018 | 0.7280 | 0.7300 | +0.0020 |
| Gradient boosting (scikit-learn) | 0.8417 | 0.8442 | +0.0025 | 0.7150 | 0.7160 | +0.0010 |
| Random forest | 0.8413 | 0.8431 | +0.0018 | 0.7138 | 0.7166 | +0.0028 |
| AdaBoost | 0.8316 | 0.8349 | +0.0033 | 0.7032 | 0.7079 | +0.0046 |
| Decision tree | 0.8291 | 0.8334 | +0.0043 | 0.6869 | 0.6924 | +0.0055 |
| Logistic regression | 0.8129 | 0.8131 | +0.0002 | 0.6464 | 0.6465 | +0.0001 |
| PCA + logistic regression | 0.8104 | 0.8111 | +0.0007 | 0.6366 | 0.6403 | +0.0037 |

Tuning helped almost every model a little, and helped the weaker models more. The one exception is CatBoost at T-6 h, which got slightly worse (-0.0020). Settings that looked best on June did not carry over to July to November for that model.

### 7.3 Is the best model really better?

LightGBM came first at both checkpoints. We compared it with the runner-up fold by fold and seed by seed (15 pairs each): LightGBM beat CatBoost at T-30 by 0.0006 ROC-AUC and beat XGBoost at T-6 h by 0.0009, winning all 15 pairs both times. The Wilcoxon test gives p = 0.00006, the smallest value possible with 15 pairs. We would not oversell that. The differences are tiny, the three seeds inside each month are not independent, and LightGBM, XGBoost and CatBoost are for practical purposes tied.

### 7.4 PCA against no PCA

Logistic regression on the 82 prepared columns scored 0.8131 (T-30) and 0.6465 (T-6 h). With PCA keeping about 99% of the variance (about 53 components) it scored slightly lower: 0.8111 and 0.6403. A sweep over how much variance PCA keeps showed the same pattern, with scores rising steadily as more variance is kept and never passing the version without PCA. In this problem, the information that matters is spread over many columns, and compressing it only loses some of it.

## 8. Analysis of the results and the metrics

### 8.1 The metrics, and why we use several

- **ROC-AUC.** The chance that a randomly chosen late flight gets a higher score than a randomly chosen on-time one. 0.5 is guessing and 1.0 is perfect. It measures ranking and does not depend on the late rate.
- **PR-AUC (average precision).** Summarises the trade-off between precision (how many flagged flights really are late) and recall (how many late flights we catch). It is more sensitive to the rare class, but its baseline equals the late rate, so it is not comparable between months with different late rates.
- **PR-lift.** PR-AUC divided by the late rate. A useless model scores 1.0. This makes months and the test period comparable. For example, September and October have the lowest ROC-AUC but the highest PR-lift (about 4.8), simply because only 13% of their flights are late.
- **Brier score.** The average squared gap between the predicted probability and what happened (0 or 1). Lower is better, and it penalises overconfident or badly calibrated probabilities.
- **ECE (expected calibration error).** Used in the calibration analysis: how far predicted probabilities are from observed frequencies, averaged over bins.
- **Precision, recall and F1** at chosen thresholds, for the threshold analysis.

### 8.2 Reading the benchmark

- **Boosted trees lead.** LightGBM, XGBoost and CatBoost are within 0.001 ROC-AUC of each other at both checkpoints. Next come gradient boosting and random forest, then AdaBoost and the decision tree, then logistic regression.
- **The month matters more than the model.** Every model dips in September and October and recovers in November, because the late rate falls to 13% and the prediction gets harder in ROC terms. The month-to-month swing (about 0.02 to 0.03 ROC-AUC) is larger than the gap between the top models.
- **Six hours ahead is far harder.** The best model drops from about 0.853 to about 0.731 ROC-AUC. Non-linear models lose less: the gap between boosted trees and logistic regression grows from about 0.04 at T-30 to about 0.08 at T-6 h.
- **AdaBoost ranks flights decently but its probabilities are poor.** Its Brier score (0.158 and 0.161) is nearly double that of the others (0.084 to 0.092 at T-30).

### 8.3 Extra analysis

All of these use development data only, and LightGBM (our best model) unless stated.

**Which information matters (feature-group ablation).** We trained the model with each group removed, and with each group alone.

| Condition | T-30 ROC-AUC (full model 0.8528) | T-6 h ROC-AUC (full model 0.7309) |
| --- | --- | --- |
| Without schedule | 0.8134 | 0.6390 |
| Without aircraft | **0.7512** | 0.7301 |
| Without airport load | 0.8487 | 0.7255 |
| Without weather | 0.8520 | 0.7229 |
| Schedule alone | 0.7103 | 0.7104 |
| Aircraft alone | 0.7795 | **0.5315** |
| Airport load alone | 0.6680 | 0.6051 |
| Weather alone | 0.5913 | 0.5923 |

This answers the question at the heart of the project. Half an hour before departure, the aircraft group (did the previous flight land, and how late) is the most valuable information: removing it costs 0.10 ROC-AUC. Six hours before, it is worth almost nothing (0.0008), because the previous flight has usually not landed yet. All that is left to lean on is the timetable. Weather adds surprisingly little at either time.

**What drives individual predictions (SHAP).** At T-30 the top features are the previous flight's delay, whether it had landed, the scheduled turnaround time and the airport's recent late rate. At T-6 h the top features are the hour of departure, the month and the turnaround time. A previous-leg delay above about 0 to 30 minutes pushes the prediction up sharply and then levels off, and a high recent late rate at the origin raises risk steadily.

**Can we trust the probabilities (calibration).** The boosted models are already well calibrated. Platt scaling and isotonic regression, fitted on the latest part of each training fold, reduce the calibration error a little (at T-30 from about 0.013 to about 0.007; at T-6 h from about 0.033 to about 0.022). The reliability curves of raw and calibrated predictions almost overlap on the chart.

**Turning probabilities into decisions (thresholds).**

| Checkpoint | Operating point | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| T-30 | best F1 (threshold 0.35) | 0.738 | 0.584 | 0.652 |
| T-30 | flag the riskiest 5% of flights | 0.929 | 0.280 | 0.427 |
| T-30 | flag the riskiest 10% of flights | 0.809 | 0.480 | 0.596 |
| T-6 h | best F1 (threshold 0.25) | 0.382 | 0.494 | 0.431 |
| T-6 h | flag the riskiest 5% of flights | 0.609 | 0.179 | 0.275 |
| T-6 h | flag the riskiest 10% of flights | 0.485 | 0.284 | 0.354 |

At T-30 the riskiest 5% of flights are late 93% of the time, which is a useful warning list. At T-6 h that falls to 61%.

**Does old data help (time drift).** Training on everything earlier beat training on only the last 90 days in every fold at both checkpoints, by 0.001 to 0.011 ROC-AUC. Older data helps.

**Does class weighting help (imbalance).** No for ranking and clearly no for probabilities. Balanced class weights left ROC-AUC unchanged and lowered PR-AUC slightly, but pushed the predicted late rate to 33% against a true 17%, and multiplied the calibration error roughly twentyfold (LightGBM at T-30: 0.008 to 0.159).

**Where the model struggles (error analysis).** It is weakest for early-morning departures (ROC-AUC 0.63 at 5 a.m. at T-30, against about 0.88 in the evening), for small carriers like HA, and for airports such as MIA and DTW. The predicted probabilities still track the observed late rate closely inside each group.

## 9. Graphs

**Model performance, tuned, with spread over folds and seeds:**

![Models at T-30](../results/report/fig_models_T30.png)

![Models at T-6 h](../results/report/fig_models_T360.png)

**The same model before and after tuning:**

![Tuned versus untuned at T-30](../results/report/fig_tuned_vs_untuned_T30.png)

![Tuned versus untuned at T-6 h](../results/report/fig_tuned_vs_untuned_T360.png)

**Performance month by month (the September and October dip):**

![ROC-AUC by month at T-30](../results/benchmark/roc_by_fold_T30.png)

![ROC-AUC by month at T-6 h](../results/benchmark/roc_by_fold_T360.png)

**30 minutes ahead against 6 hours ahead:**

![Checkpoint comparison](../results/report/fig_checkpoints.png)

**What information matters (ablation):**

![Ablation at T-30](../results/ablation/ablation_T30.png)

![Ablation at T-6 h](../results/ablation/ablation_T360.png)

**Explanations, calibration and decisions:**

![SHAP importance at T-30](../results/analysis/shap_importance_T30.png)

![SHAP dependence at T-30](../results/analysis/shap_dependence_T30.png)

![Calibration at T-30](../results/analysis/calibration_T30.png)

![Precision and recall at T-30](../results/analysis/threshold_T30.png)

**Other analyses:**

![PCA sweep](../results/analysis/pca_sweep.png)

![Time drift at T-30](../results/analysis/drift_T30.png)

![Class weights](../results/analysis/imbalance.png)

**Cross-validation against the final test:**

![Cross-validation against test](../results/report/fig_cv_vs_test.png)

## 10. Final inferences and the final predictions

### 10.1 The final test

For the last step we trained every model on all development data (to 6 December) with its tuned settings, three seeds each, and scored the 24 days of December we had never touched. The test run happened once. The 95% intervals come from 1,000 bootstrap resamples of the test flights. "CV" is the tuned cross-validation ROC-AUC for comparison.

**T-30 (230,302 flights, 24.03% late):**

| Rank | Model | Test ROC-AUC [95% CI] | PR-AUC | PR-lift | Brier score | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | LightGBM | 0.8736 [0.8717, 0.8755] | 0.7795 | 3.24 | 0.1011 | 0.8528 |
| 2 | XGBoost | 0.8735 [0.8716, 0.8754] | 0.7793 | 3.24 | 0.1013 | 0.8521 |
| 3 | CatBoost | 0.8728 [0.8710, 0.8747] | 0.7781 | 3.24 | 0.1016 | 0.8522 |
| 4 | Random forest | 0.8669 [0.8650, 0.8688] | 0.7679 | 3.20 | 0.1036 | 0.8432 |
| 5 | Gradient boosting (scikit-learn) | 0.8664 [0.8645, 0.8683] | 0.7680 | 3.20 | 0.1039 | 0.8441 |
| 6 | AdaBoost | 0.8584 [0.8564, 0.8604] | 0.7536 | 3.14 | 0.1635 | 0.8359 |
| 7 | Decision tree | 0.8576 [0.8555, 0.8596] | 0.7536 | 3.14 | 0.1057 | 0.8334 |
| 8 | Logistic regression | 0.8380 [0.8357, 0.8401] | 0.7242 | 3.01 | 0.1125 | 0.8131 |
| 9 | PCA + logistic regression | 0.8362 [0.8338, 0.8383] | 0.7215 | 3.00 | 0.1128 | 0.8111 |
| 10 | Majority baseline | 0.5000 [0.5000, 0.5000] | 0.2403 | 1.00 | 0.1847 | 0.5000 |

**T-6 h (230,304 flights, 24.03% late):**

| Rank | Model | Test ROC-AUC [95% CI] | PR-AUC | PR-lift | Brier score | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | LightGBM | 0.7469 [0.7446, 0.7494] | 0.5309 | 2.21 | 0.1558 | 0.7308 |
| 2 | XGBoost | 0.7467 [0.7444, 0.7491] | 0.5310 | 2.21 | 0.1561 | 0.7299 |
| 3 | CatBoost | 0.7411 [0.7389, 0.7434] | 0.5246 | 2.18 | 0.1581 | 0.7245 |
| 4 | Random forest | 0.7312 [0.7289, 0.7336] | 0.5111 | 2.13 | 0.1580 | 0.7166 |
| 5 | Gradient boosting (scikit-learn) | 0.7299 [0.7275, 0.7323] | 0.5114 | 2.13 | 0.1589 | 0.7160 |
| 6 | AdaBoost | 0.7211 [0.7189, 0.7234] | 0.4938 | 2.06 | 0.1766 | 0.7071 |
| 7 | Decision tree | 0.7019 [0.6992, 0.7045] | 0.4776 | 1.99 | 0.1634 | 0.6922 |
| 8 | Logistic regression | 0.6477 [0.6452, 0.6501] | 0.3825 | 1.59 | 0.1774 | 0.6465 |
| 9 | PCA + logistic regression | 0.6424 [0.6398, 0.6450] | 0.3753 | 1.56 | 0.1781 | 0.6403 |
| 10 | Majority baseline | 0.5000 [0.5000, 0.5000] | 0.2403 | 1.00 | 0.1847 | 0.5000 |

### 10.2 What we conclude

1. **Boosted trees are the right tool here.** LightGBM, XGBoost and CatBoost lead at both checkpoints, in cross-validation and on the untouched test month. Simple models are far behind, and the gap is much larger six hours ahead.
2. **The ranking from cross-validation held up on the test month.** LightGBM was first at both checkpoints, in cross-validation and on the test. Only very close neighbours swapped places (XGBoost and CatBoost; random forest and gradient boosting at T-30). The top two are within 0.0001 to 0.0002 ROC-AUC of each other, and their confidence intervals overlap almost completely, so we cannot claim LightGBM is better than XGBoost.
3. **Test ROC-AUC is higher than cross-validation, but PR-lift is lower.** For LightGBM at T-30 the test ROC-AUC is 0.874 against 0.853 in CV, but PR-lift is 3.24 against 4.18. The test month has more late flights (24% against 13 to 23%), which pushes PR-AUC up without making the model better at finding late flights. We therefore compare PR-lift, not PR-AUC, across periods. Why the test ROC-AUC is higher is only a guess: more training data, and the particular pattern of December. We did not test that.
4. **Predicting early is hard because the key information is not there yet.** Half an hour before departure, the best model reaches about 0.87 ROC-AUC. Six hours before, it reaches about 0.75. The ablation shows why: the previous flight's status is the strongest signal at T-30 and is mostly missing at T-6 h.
5. **Tuning gave small but mostly consistent gains,** and PCA did not help logistic regression.
6. **The probabilities are usable.** The boosted models are well calibrated out of the box, so a predicted 0.3 really means roughly a 30% chance. Balanced class weights would have broken that.

### 10.3 The prediction for every flight

The final prediction for every flight in the test period is saved in two files:

- `results/final/test_predictions_T30.csv` (230,302 flights)
- `results/final/test_predictions_T360.csv` (230,304 flights)

Each row is one flight, with its departure time, airline, origin, destination, whether it really was late (`actual_late`), and one column per model with the predicted probability of being late, averaged over the three seeds. A few rows from the T-30 file, for four models:

| Departure (UTC) | Airline | From | To | Actually late | LightGBM | XGBoost | Logistic regression | AdaBoost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2015-12-08 00:00 | DL | DCA | ATL | 0 | 0.05424 | 0.05856 | 0.06281 | 0.3457 |
| 2015-12-08 00:00 | AA | DFW | ORD | 0 | 0.0638 | 0.06493 | 0.09451 | 0.3364 |
| 2015-12-08 00:00 | DL | SLC | DCA | 0 | 0.07257 | 0.06891 | 0.05679 | 0.35305 |
| 2015-12-08 00:00 | MQ | ORD | CVG | 0 | 0.17253 | 0.17918 | 0.12158 | 0.42832 |
| 2015-12-08 00:00 | UA | ORD | EWR | 1 | 0.46702 | 0.46175 | 0.25544 | 0.46779 |
| 2015-12-08 00:00 | AA | BOS | LGA | 0 | 0.02821 | 0.02715 | 0.06502 | 0.29858 |

To turn a probability into a yes or no, choose a threshold. For example, at T-30 a threshold of 0.35 gives the best balance between precision (0.74) and recall (0.58) for LightGBM. A higher threshold flags fewer flights but is right more often. The raw per-run arrays are also kept in `results/final/preds/`.

Only the test flights have final predictions. The 3.3 million development flights were used for training and validation, and were only predicted out of fold, one month at a time, so a "final prediction for every development flight" does not exist and would not mean anything.

## 11. Limitations

- **One year and 25 airports.** There is no multi-year seasonality, and smaller airports are missing. The test period, December, is unusual (holiday travel, winter weather) and has a higher late rate than any validation month.
- **Missing information.** The data has no crew, maintenance, air-traffic-control or cancellation information, and weather comes from a single station per airport, up to three hours old.
- **Time zones** were assigned by state with overrides and checked on January only. Eleven rows on daylight-saving boundaries were dropped.
- **Tuning** gave small gains, was done on one month, and was not strictly repeatable for the slowest models. CatBoost's tuned settings did not transfer to the later months.
- **Statistical tests** treat the fold-and-seed pairs as independent, which they are not, so the p-values are optimistic.
- **Several analyses use one seed and one model.** They are good for understanding, but they have no error bars.
- **Fit times** in the benchmark are inflated because several jobs shared the machine, so only their order is meaningful.
- **The data preparation phase** (cleaning, UTC conversion, feature construction) was completed before the modelling work and is checked here only through the checksums and the automated tests.
- **The test run was restarted twice** because of processor and GPU memory problems. Only unfinished fits were repeated, and no finished prediction was changed.

## 12. Reproducibility

Everything needed is in the repository. Hardware used: an Intel Core i9-12900K (24 processors), 62 GB RAM and an NVIDIA GeForce RTX 5060 Ti with 16 GB. Software: Python 3.12.16, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, Optuna 5.1.0, pandas 2.3.3, NumPy 2.1.3, SHAP 0.54.1.

```
python verify_freeze.py               # frozen data unchanged
python -m pytest -q                   # 17 tests
python run_cv.py                      # untuned cross-validation (resumable)
python tune.py                        # Optuna on the June fold
./run_step4.sh launch                 # tuned cross-validation
python analysis/benchmark_report.py   # tables and charts of the benchmark
./run_step5.sh launch                 # the extra analyses
python run_final.py --confirm         # the one test run (do not repeat)
```

A longer technical write-up with every number and every decision is in `docs/PROJECT_REPORT.md`.

---

## Appendix A. Column audit

Every column in the frozen files, with its type and the reason it is allowed or excluded. "Input" columns are the 25 features; everything else is bookkeeping, the label, or outcome-like and is never given to a model.

| Column | Type | Role | Why |
| --- | --- | --- | --- |
| dep_hour | known-in-advance | input | Hour of scheduled local departure |
| dow | known-in-advance | input | Day of week of scheduled departure |
| MONTH | known-in-advance | input | Calendar month from the schedule |
| AIRLINE | static | input | Carrier identity |
| ORIGIN_AIRPORT | static | input | Route origin |
| DESTINATION_AIRPORT | static | input | Route destination |
| DISTANCE | static | input | Route property |
| SCHEDULED_TIME | known-in-advance | input | Published scheduled block time |
| origin_sched_deps_hr | known-in-advance | input | Scheduled departures at origin in that UTC hour (published schedule, incl. later-cancelled) |
| turn_slack_min | known-in-advance | input | Scheduled arrival of previous leg to this scheduled departure |
| prev_landed_by_T | observed-by-T | input | 1 if the aircraft's previous leg had landed at or before T |
| prev_arr_delay_T | observed-by-T | input | Previous leg arrival delay, only if landed at or before T, else missing |
| origin_dep_cnt_120 | observed-by-T | input | Departures from origin in the 120 min up to T |
| origin_late_rate_120 | observed-by-T | input | Share of those departures that were >=15 min late |
| origin_mean_delay_120 | observed-by-T | input | Mean departure delay of those departures |
| wx_tmpf | observed-by-T | input | Latest IEM ASOS/METAR 'tmpf' at or before T (<=3h old) |
| wx_dwpf | observed-by-T | input | Latest IEM ASOS/METAR 'dwpf' at or before T (<=3h old) |
| wx_relh | observed-by-T | input | Latest IEM ASOS/METAR 'relh' at or before T (<=3h old) |
| wx_drct | observed-by-T | input | Latest IEM ASOS/METAR 'drct' at or before T (<=3h old) |
| wx_sknt | observed-by-T | input | Latest IEM ASOS/METAR 'sknt' at or before T (<=3h old) |
| wx_gust | observed-by-T | input | Latest IEM ASOS/METAR 'gust' at or before T (<=3h old) |
| wx_vsby | observed-by-T | input | Latest IEM ASOS/METAR 'vsby' at or before T (<=3h old) |
| wx_p01i | observed-by-T | input | Latest IEM ASOS/METAR 'p01i' at or before T (<=3h old) |
| wx_skyc1 | observed-by-T | input | Latest IEM ASOS/METAR 'skyc1' at or before T (<=3h old) |
| wx_age_min | observed-by-T | input | Age of the weather observation at T |
| LATE | label | not an input | DEPARTURE_DELAY >= 15; target, never an input |
| split | bookkeeping | not an input | dev / gap / test tag from sched_dep_utc |
| sched_dep_utc | bookkeeping | not an input | Scheduled departure in UTC; used for splits |
| T | bookkeeping | not an input | Checkpoint time = scheduled departure minus lead |
| TAIL_NUMBER | bookkeeping | not an input | Key only, never an input |
| DEPARTURE_DELAY | outcome-like | not an input | Post-hoc analysis only, never an input |
| DIVERTED | outcome-like | not an input | Post-hoc analysis only, never an input |
| AIR_SYSTEM_DELAY | outcome-like | not an input | Delay cause, known only afterwards; post-hoc analysis only, never an input |
| SECURITY_DELAY | outcome-like | not an input | Delay cause, known only afterwards; post-hoc analysis only, never an input |
| AIRLINE_DELAY | outcome-like | not an input | Delay cause, known only afterwards; post-hoc analysis only, never an input |
| LATE_AIRCRAFT_DELAY | outcome-like | not an input | Delay cause, known only afterwards; post-hoc analysis only, never an input |
| WEATHER_DELAY | outcome-like | not an input | Delay cause, known only afterwards; post-hoc analysis only, never an input |

## Appendix B. Tuned settings

**T-30:**

| Model | Tuned settings |
| --- | --- |
| AdaBoost | n_estimators=316, learning_rate=0.93796, tree_max_depth=4 |
| CatBoost | iterations=1480, learning_rate=0.03662, depth=10, l2_leaf_reg=18.33965 |
| Decision tree | max_depth=14, min_samples_leaf=306, ccp_alpha=0.0 |
| Gradient boosting (scikit-learn) | n_estimators=393, learning_rate=0.04414, max_depth=6, subsample=0.91683 |
| LightGBM | n_estimators=1150, learning_rate=0.01548, num_leaves=243, min_child_samples=134, subsample=0.67111, colsample_bytree=0.50811, reg_lambda=0.68191 |
| Logistic regression | C=0.00181 |
| PCA + logistic regression | pca__n_components=0.98893, C=0.00139 |
| Random forest | n_estimators=372, max_depth=24, min_samples_leaf=25, max_features=0.5 |
| XGBoost | n_estimators=1010, learning_rate=0.0113, max_depth=10, min_child_weight=4.33848, subsample=0.57809, colsample_bytree=0.55936, reg_lambda=0.00382 |

**T-6 h:**

| Model | Tuned settings |
| --- | --- |
| AdaBoost | n_estimators=280, learning_rate=0.62508, tree_max_depth=4 |
| CatBoost | iterations=596, learning_rate=0.02407, depth=10, l2_leaf_reg=17.97816 |
| Decision tree | max_depth=14, min_samples_leaf=306, ccp_alpha=0.0 |
| Gradient boosting (scikit-learn) | n_estimators=296, learning_rate=0.02769, max_depth=6, subsample=0.66858 |
| LightGBM | n_estimators=1034, learning_rate=0.0104, num_leaves=354, min_child_samples=196, subsample=0.56859, colsample_bytree=0.61653, reg_lambda=0.00141 |
| Logistic regression | C=0.001 |
| PCA + logistic regression | pca__n_components=0.98936, C=0.00135 |
| Random forest | n_estimators=450, max_depth=21, min_samples_leaf=30, max_features=0.5 |
| XGBoost | n_estimators=887, learning_rate=0.01007, max_depth=10, min_child_weight=75.35262, subsample=0.62003, colsample_bytree=0.60138, reg_lambda=0.05869 |
