# Predicting Flight Departure Delays — Full Project Report

*Machine Learning Course Project · Topic 2*
*Repository: https://github.com/Aakash-cloud1/Flight_Departure_Delay_Prediction*

---

## 1. The Question We Are Trying to Answer

We have all been in that frustrating situation: you are sitting at the gate, the board says "On Time", and then — without much warning — it quietly isn't. The question we set out to answer is a simple one: **can a computer see that coming?**

Specifically, we build a system that looks at a single scheduled flight and, using only information that would genuinely be available at a chosen moment before departure, tells you the probability that the flight will leave the gate **15 or more minutes late**. We call that outcome `LATE`.

We asked the question at two different moments in time:

- **T-30 minutes** — half an hour before the scheduled departure. At this point, the aircraft is usually already parked at the gate, and the previous flight it operated has often already landed.
- **T-6 hours** — six hours before. This is early enough that most of the above is still unknown.

The difference between those two horizons turns out to be the most interesting thing in the entire project.

---

## 2. The Golden Rule: The Checkpoint Principle

Before we describe anything else, we need to explain the rule that every single design decision in this project comes back to.

> **A prediction made at time T may only use the published schedule, static flight facts (airline, route, distance), and anything that has actually been observed at or before T. It may not use anything about the flight's own actual departure, taxi time, or arrival, and it may not use any statistic computed from data after T or from the test period.**

We call this the checkpoint rule. It sounds obvious, but it is surprisingly easy to break accidentally. A model that quietly peeks at the future will look spectacular on paper and be completely useless in the real world. Almost every unusual decision in the data preparation and modelling phases exists specifically to prevent this.

---

## 3. Data Sources and Team

### 3.1 Where the data came from

**Flights.** US Department of Transportation, Bureau of Transportation Statistics (BTS), *Airline On-Time Performance Data*, calendar year 2015. We obtained this through a Kaggle copy (`aakashattuluri/ml-fddp-data`), which contains about 5.8 million flights across 31 columns. The original source is the BTS; Kaggle is just a convenient mirror.

**Weather.** Iowa Environmental Mesonet (IEM), ASOS/METAR archive. We downloaded hourly weather observations for our 25 airports on 26 November 2026, covering 30 December 2014 through 2 January 2016 (UTC). The fields include temperature, dew point, humidity, wind direction and speed, gusts, visibility, precipitation in the last hour, and sky cover.

### 3.2 Team

| Name | Roll Number | What They Did |
| --- | --- | --- |
| [name] | [roll number] | Data preparation and freeze |
| [name] | [roll number] | Modelling framework and cross-validation |
| [name] | [roll number] | Tuning, extra analysis, and UI |
| [name] | [roll number] | Report and viva preparation |

---

## 4. Data Preparation: Turning a Messy File Into Something Trustworthy

### 4.1 The challenge

The raw flight data is a single large CSV. Converting it into something a model can safely learn from required solving several non-obvious problems.

**Time zones.** The raw departure and arrival times are stored as local HHMM integers — no time zone column, no date, and they wrap at midnight. We needed to put every event on a single UTC clock. We assigned each airport a time zone (using state defaults, with hand-coded overrides for 24 airports in states that span two zones) and then validated the assignments against January's scheduled flights, which are in standard time and so are unambiguous. This check caught one error: South Bend, Indiana was wrongly placed in Central time.

**October's missing airport codes.** For some reason, October stores departure and arrival airports as numeric IDs instead of IATA codes (affecting about 486,000 rows). We recovered the codes by matching each October flight to the same flight in September and November (using airline, flight number, scheduled departure and arrival times, and distance as the key) and taking a majority vote. 2,473 rows that couldn't be matched were dropped.

**Cancelled flights.** Cancelled flights are excluded from the final dataset, as the project brief requires. However, we kept them in the working table until after all schedule-based features (like "how many departures are planned at this airport this hour?") were computed — because at time T, nobody knew yet which flights would be cancelled.

**Daylight saving edge cases.** Eleven rows fell on daylight-saving time boundaries where the local time is genuinely ambiguous. They were dropped rather than guessed.

**Weather joining.** For each flight, we attached the most recent weather observation at or before time T at the departure airport, with a maximum tolerance of three hours. If the most recent reading was older than that, we used no weather. We also stored the age of the weather reading as a feature in its own right.

### 4.2 Row-count waterfall

Starting from 5,819,079 rows:

| Stage | Rows remaining |
| --- | --- |
| After removing unmapped October rows and daylight-saving drops | 5,816,595 |
| After removing cancelled flights | 5,726,724 |
| After restricting to the 25 busiest origin airports | 3,584,609 (T-30) / 3,584,630 (T-6 h) |

The 25 airports are: ATL, ORD, DFW, DEN, LAX, SFO, PHX, IAH, LAS, MSP, MCO, SEA, DTW, BOS, EWR, CLT, LGA, SLC, JFK, BWI, MDW, DCA, FLL, SAN, MIA. They cover about 63% of US flights.

### 4.3 How we split time

We never split randomly. Flights on the same day, at the same airport, on the same aircraft are very closely related — a random split would put near-identical flights on both sides and reward memorisation. Instead:

- **Development data** (Jan 1 to Dec 6, 2015): 3,344,229 and 3,344,247 flights (T-30 and T-6 h)
- **Gap day** (Dec 7): 10,078 and 10,079 flights, never used for anything
- **Test data** (Dec 8 to Dec 31): 230,302 and 230,304 flights, used **exactly once**, at the very end

For cross-validation, we used five rolling folds validating on July, August, September, October, and November — each fold trains on all development data before it (minus one gap day), and validates on the target month. A separate "tuning fold" using June was set aside specifically for hyperparameter search, so the five reported validation months were never used to pick settings.

> [!NOTE]
> The test period (December) is atypical. It has a higher late rate (24%) than any validation month, partly because of holiday travel and winter weather. This is a known limitation, and we address it in the conclusions.

### 4.4 Leakage tests

We ran a battery of automated checks to confirm that the checkpoint rule was not accidentally violated:

- Brute-force recomputation of airport-load features for 200 random flights
- Verification that every `prev_arr_delay_T` value corresponds to a previous arrival that actually happened at or before T
- Confirmation that weather age is always non-negative
- A single-feature screen (training a depth-limited tree on each feature individually) — the strongest single feature reached 0.73 ROC-AUC, so no one column gives the label away
- Assertion that T-30 scores higher than T-6 h (a sanity check on the pipeline ordering)

All tests passed.

### 4.5 The frozen dataset

Once preparation was complete, we "froze" the output: five files with SHA-256 checksums, stored read-only. The rule after freezing is that no modelling code may change these files. Any change would create `data-v2` and require rerunning every model. This keeps the experiment honest.

---

## 5. What We Are Predicting, and How We See the Data First

### 5.1 Exploratory Data Analysis

Before fitting a single model, we spent time understanding what the data actually looks like. All EDA used only the development set (never the test period).

**Delays are seasonal.** The late rate peaked in June (25.5%) and February (23.8%), and hit its lowest point in September (13.6%) and October (13.2%). December 1–6 was 14.4% — lower than most months, which makes the test period's 24.0% rate feel even more unusual.

**They build through the day.** Only about 6% of flights leaving at 5 a.m. are late. By 6–8 p.m. that rises to around 28%. This "delay accumulation" through the day is one of the most reliable patterns in the data.

**Airlines differ substantially.** Spirit (NK) and United (UA) were late 28.2% and 24.6% of the time. Hawaiian (HA) and Alaska (AS) were the most punctual, at 7.7% and 11.2%.

**So do airports.** Salt Lake City (SLC) and Minneapolis (MSP) were the most reliable, at 11.8% and 14.4%. Baltimore (BWI) and Chicago Midway (MDW) were the least, at 23.9% and 23.5%.

**The previous flight is by far the strongest signal.** If the aircraft's previous leg had not landed by 30 minutes before departure, the flight was late 78.6% of the time. If the previous leg arrived 15–30 minutes early, the late rate dropped to around 8%. This single observation explains most of the difference between the 30-minute and 6-hour horizons.

**Weather adds something, but not as much as you might expect.** The late rate rises with wind speed and precipitation and falls as visibility improves — but the effect is modest compared with the aircraft's history.

**Missing values are themselves informative.** `prev_arr_delay_T` (the previous flight's delay) is missing for 12.4% of flights at T-30 but for 80.5% at T-6 h. The model at T-6 h has to work without this crucial piece of information most of the time.

---

## 6. The 25 Features We Used

We chose features by one rule: **can this value be known at time T?** That resulted in 25 features in four groups:

| Group | Features | What it captures |
| --- | --- | --- |
| **Schedule (10)** | Hour of departure, day of week, month, airline, origin, destination, distance, scheduled flight time, number of scheduled departures at the origin that hour, scheduled turnaround time | Everything in the published timetable |
| **Aircraft (2)** | Whether the previous leg landed by T, and how late it arrived | Delay carried over from the aircraft's last trip |
| **Airport load (3)** | Departures from the origin in the last 2 hours, the share that were late, their average delay | How the airport is coping right now |
| **Weather (10)** | Temperature, dew point, humidity, wind direction, wind speed, gust, visibility, rain in the last hour, sky cover, and the age of the weather reading | The latest observed conditions |

The column audit in `column_audit.csv` lists every column in the frozen files with its type and the reason it is allowed or excluded.

---

## 7. How We Preprocessed Features (Always Inside the Training Fold)

Different model families need different input formats. All preprocessing is done as the first step of a scikit-learn Pipeline, so it is always fitted on the training rows and never on the validation or test rows.

| Preprocessing type | Used by | What it does |
| --- | --- | --- |
| **Linear** | Logistic regression, PCA + logistic regression | Fills gaps with the training median (and adds a "was missing" flag column), standardises numbers, one-hot encodes low-cardinality categories, and cross-fitted target-encodes the destination airport. Result: 82 input columns. |
| **Tree** | Decision tree, random forest, AdaBoost, scikit-learn gradient boosting | Same as linear but without scaling, and ordinal codes instead of one-hot. |
| **Native** | XGBoost, LightGBM | No imputation (the libraries handle missing values themselves). Categories become `pandas.Categorical` with the vocabulary learned from the training fold. |
| **CatBoost** | CatBoost | No imputation; categories passed as strings; CatBoost handles its own target encoding internally. |

The destination airport has hundreds of unique values, which makes one-hot encoding impractical. We used cross-fitted target encoding — each training row is encoded using statistics from the other rows, so no row ever sees its own label.

---

## 8. The Ten Models

| Model | What it is |
| --- | --- |
| **Majority baseline** | Always predicts the overall late rate. Its ROC-AUC is exactly 0.5. Everything else must beat this. |
| **Logistic regression** | A weighted sum of the features turned into a probability. Simple and interpretable. |
| **PCA + logistic regression** | The same, after first compressing the 82 features into fewer combined components. The required PCA comparison. |
| **Decision tree** | A single flowchart of yes/no questions about the features. |
| **Random forest** | Hundreds of decision trees trained on random slices of the data, their predictions averaged. |
| **AdaBoost** | Many small trees built in sequence, each concentrating on the flights the previous ones got wrong. |
| **Gradient boosting (scikit-learn)** | Trees built in sequence, each correcting the errors of the sum so far. |
| **XGBoost** | A fast, heavily engineered gradient boosting library. Ran on the GPU. |
| **LightGBM** | Another fast gradient boosting library, which grows trees leaf by leaf. Ran on the CPU. |
| **CatBoost** | Gradient boosting with built-in handling for categorical features. Ran on the GPU. |

For computational practicality, random forest was trained on a 1-million-row subsample, and AdaBoost and scikit-learn gradient boosting on 400,000 rows. All models are always scored on the full validation month.

---

## 9. Untuned Results (Default Settings)

We ran all ten models with reasonable default settings as a baseline. Mean ROC-AUC across five validation months:

| Model | T-30 ROC-AUC | T-6 h ROC-AUC |
| --- | --- | --- |
| LightGBM | 0.8515 ± 0.0106 | 0.7287 ± 0.0086 |
| CatBoost | 0.8511 ± 0.0115 | 0.7264 ± 0.0092 |
| XGBoost | 0.8505 ± 0.0106 | 0.7279 ± 0.0086 |
| Gradient boosting | 0.8417 ± 0.0123 | 0.7150 ± 0.0106 |
| Random forest | 0.8413 ± 0.0116 | 0.7138 ± 0.0119 |
| AdaBoost | 0.8316 ± 0.0118 | 0.7032 ± 0.0105 |
| Decision tree | 0.8291 ± 0.0121 | 0.6869 ± 0.0162 |
| Logistic regression | 0.8129 ± 0.0131 | 0.6464 ± 0.0161 |
| PCA + logistic regression | 0.8104 ± 0.0122 | 0.6366 ± 0.0144 |
| Majority baseline | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 |

Three things stand out immediately:

1. The majority baseline scores exactly 0.5 — a sanity check that the pipeline is working.
2. Boosted tree methods (LightGBM, XGBoost, CatBoost) are clearly ahead of everything else.
3. The drop from T-30 to T-6 h is much larger for simpler models than for boosted ones.

---

## 10. Hyperparameter Tuning

### 10.1 Why we bothered

Tuning matters for fairness, not just performance. We did not want any model to perform badly simply because its default settings happened to be a poor fit for this data. Every model deserved a fair shot with settings optimised for this problem.

### 10.2 How we did it

We used **Optuna** with its Tree-structured Parzen Estimator (TPE) sampler — instead of random search, it learns from earlier trials which regions of the parameter space look promising and proposes those next. We gave every model exactly 40 trials, all targeting June's validation ROC-AUC (June was set aside specifically for tuning, so the five reported months were never involved).

Tuning was done on a separate June fold: train on January to May, validate on June. The search spaces were defined in advance in the config file.

### 10.3 What happened during tuning

Two practical issues came up. LightGBM and random forest stalled when too many multi-threaded jobs shared the 24 available processor cores, so their thread counts were capped and the studies restarted. For the slowest single-threaded models (AdaBoost and scikit-learn gradient boosting), we ran several trials of the same study in parallel to use idle cores. The practical effect is that the trial order for those models is not strictly deterministic. Every model still ended up with exactly 40 completed trials.

### 10.4 The tuning gains

| Model | T-30 untuned → tuned | T-6 h untuned → tuned | T-30 gain | T-6 h gain |
| --- | --- | --- | --- | --- |
| LightGBM | 0.8654 → 0.8673 | 0.7422 → 0.7464 | +0.0019 | +0.0042 |
| CatBoost | 0.8660 → 0.8671 | 0.7380 → 0.7424 | +0.0012 | +0.0043 |
| XGBoost | 0.8645 → 0.8669 | 0.7421 → 0.7466 | +0.0024 | +0.0045 |
| Gradient boosting | 0.8568 → 0.8598 | 0.7289 → 0.7338 | +0.0029 | +0.0049 |
| Random forest | 0.8560 → 0.8585 | 0.7299 → 0.7339 | +0.0025 | +0.0040 |
| AdaBoost | 0.8492 → 0.8538 | 0.7206 → 0.7263 | +0.0046 | +0.0057 |
| Decision tree | 0.8435 → 0.8477 | 0.7087 → 0.7139 | +0.0043 | +0.0052 |
| Logistic regression | 0.8337 → 0.8338 | 0.6587 → 0.6617 | +0.0001 | +0.0030 |
| PCA + logistic regression | 0.8268 → 0.8321 | 0.6460 → 0.6616 | +0.0052 | +0.0156 |

Gains were small but consistent. Stronger models gained less (they were already close to their ceiling on this data) and weaker models gained more. Every model improved on its untuned score on the June fold — the basic sanity check that the tuning procedure worked.

---

## 11. Full Benchmark (Tuned Models, Five Validation Months)

### 11.1 T-30 (30 minutes before departure)

| Model | ROC-AUC | PR-AUC | PR-lift | Brier score |
| --- | --- | --- | --- | --- |
| LightGBM | **0.8528** ± 0.0107 | **0.6994** ± 0.0503 | 4.19 | 0.0837 |
| CatBoost | 0.8522 ± 0.0108 | 0.6978 ± 0.0501 | 4.18 | 0.0839 |
| XGBoost | 0.8521 ± 0.0107 | 0.6985 ± 0.0501 | 4.18 | 0.0839 |
| Gradient boosting | 0.8441 ± 0.0113 | 0.6857 ± 0.0519 | 4.10 | 0.0858 |
| Random forest | 0.8432 ± 0.0113 | 0.6851 ± 0.0512 | 4.10 | 0.0859 |
| AdaBoost | 0.8359 ± 0.0116 | 0.6702 ± 0.0524 | 4.01 | **0.1581** |
| Decision tree | 0.8334 ± 0.0116 | 0.6702 ± 0.0519 | 4.01 | 0.0876 |
| Logistic regression | 0.8131 ± 0.0130 | 0.6310 ± 0.0575 | 3.76 | 0.0923 |
| PCA + logistic regression | 0.8111 ± 0.0131 | 0.6281 ± 0.0576 | 3.74 | 0.0926 |
| Majority baseline | 0.5000 | 0.1731 ± 0.0444 | 1.00 | 0.1443 |

### 11.2 T-6 h (six hours before departure)

| Model | ROC-AUC | PR-AUC | PR-lift | Brier score |
| --- | --- | --- | --- | --- |
| LightGBM | **0.7308** ± 0.0087 | **0.4274** ± 0.0597 | 2.52 | 0.1227 |
| XGBoost | 0.7299 ± 0.0088 | 0.4269 ± 0.0598 | 2.52 | 0.1227 |
| CatBoost | 0.7245 ± 0.0095 | 0.4184 ± 0.0609 | 2.46 | 0.1238 |
| Random forest | 0.7166 ± 0.0111 | 0.4092 ± 0.0620 | 2.41 | 0.1245 |
| Gradient boosting | 0.7160 ± 0.0099 | 0.4093 ± 0.0611 | 2.41 | 0.1246 |
| AdaBoost | 0.7071 ± 0.0105 | 0.3956 ± 0.0605 | 2.33 | **0.1614** |
| Decision tree | 0.6922 ± 0.0149 | 0.3806 ± 0.0612 | 2.24 | 0.1279 |
| Logistic regression | 0.6465 ± 0.0161 | 0.2724 ± 0.0673 | 1.57 | 0.1393 |
| PCA + logistic regression | 0.6403 ± 0.0148 | 0.2665 ± 0.0668 | 1.54 | 0.1393 |
| Majority baseline | 0.5000 | 0.1731 ± 0.0444 | 1.00 | 0.1443 |

### 11.3 Notable observations

**AdaBoost ranks flights decently but its probabilities are badly miscalibrated.** Its Brier score (0.158 at T-30, 0.161 at T-6 h) is nearly double that of the other non-baseline models. It is ranking flights in the right order, but the numbers it outputs are not trustworthy probabilities.

**September and October are harder for every model.** These months have the lowest late rates (13–13.2%), and ROC-AUC dips across the board. This is not necessarily because the models are worse; it is partly because predicting a rare event is statistically harder. When we look at PR-lift instead (PR-AUC divided by the late rate), September and October actually look quite good (~4.8) because the model is finding the rare late flights efficiently.

**PCA does not help logistic regression.** A sweep over how much variance PCA keeps (80%, 90%, 95%, 99%) showed consistent performance below the no-PCA version. At 99% variance (about 54 components) PCA + logistic regression scored 0.8111 vs 0.8131 for plain logistic regression at T-30, and 0.6403 vs 0.6465 at T-6 h. The useful information is spread across many features, and compressing always loses some of it.

---

## 12. Is LightGBM Really Better?

LightGBM came first at both checkpoints. We compared it directly with its runner-up (CatBoost at T-30, XGBoost at T-6 h) fold by fold and seed by seed — 15 pairs in each comparison. LightGBM won all 15 pairs in both comparisons, and the Wilcoxon signed-rank test gives p = 0.00006 (the smallest possible value with 15 pairs).

We would not oversell this. The absolute differences are tiny (0.0006 at T-30, 0.0009 at T-6 h), the three seeds within a month are not independent, and LightGBM, XGBoost and CatBoost are for all practical purposes tied. Any of the three would be a reasonable choice for deployment.

---

## 13. Deep Analysis — What We Really Learned

### 13.1 Which information actually matters (feature-group ablation)

We trained LightGBM nine ways: once with all 25 features, once with each group removed, and once with each group alone. This is the analysis that most clearly answers the central question of the project.

| Condition | T-30 ROC-AUC | T-6 h ROC-AUC |
| --- | --- | --- |
| All features (full model) | **0.8528** | **0.7309** |
| Without schedule features | 0.8134 (−0.039) | 0.6390 (−0.092) |
| Without aircraft features | 0.7512 (−**0.102**) | 0.7301 (−0.001) |
| Without airport load | 0.8487 (−0.004) | 0.7255 (−0.005) |
| Without weather | 0.8520 (−0.001) | 0.7229 (−0.008) |
| Schedule alone | 0.7103 | 0.7104 |
| Aircraft alone | 0.7795 | **0.5315** |
| Airport load alone | 0.6680 | 0.6051 |
| Weather alone | 0.5913 | 0.5923 |

**The aircraft group tells the whole story.** At T-30, removing the two aircraft features (whether the previous flight landed, and how late) costs 0.102 ROC-AUC — by far the biggest drop. At T-6 h, those same features contribute essentially nothing (0.001 drop), because the previous flight usually hasn't landed yet (80.5% of `prev_arr_delay_T` is missing at T-6 h).

This is exactly why predicting six hours ahead is so much harder. The model's most powerful tool simply isn't available yet.

We ran this ablation across all models, and the pattern holds for every one of them. At T-30 all models rely heavily on aircraft information; at T-6 h they are all flying blind on that group.

### 13.2 What drives individual predictions (SHAP explanations)

Using SHAP on 50,000 validation flights, we found the following feature rankings by mean absolute SHAP value:

**At T-30 (30 minutes before):**
1. Previous flight's arrival delay (mean |SHAP| = 0.479)
2. Whether the previous flight landed (0.437)
3. Scheduled turnaround time (0.203)
4. Airport's recent late rate (0.154)
5. Airline (0.144)
6. Airport's mean recent delay (0.135)
7. Destination airport (0.131)
8. Month (0.126)

**At T-6 h (six hours before):**
1. Departure hour (0.279)
2. Month (0.265)
3. Scheduled turnaround time (0.265)
4. Airline (0.153)
5. Destination airport (0.113)
6. Origin airport (0.110)

The dependence plots show that a previous-leg delay above ~30 minutes pushes the probability up sharply and then levels off. The airport's current late rate is roughly monotone increasing. Time of day raises risk steadily through the afternoon and evening.

### 13.3 Can we trust the probabilities? (Calibration)

A model's probabilities are only useful if they're realistic — a flight with a 30% predicted probability should really be late about 30% of the time.

We measured this using Expected Calibration Error (ECE) and reliability curves, and applied Platt scaling and isotonic regression as potential corrections.

The good news: the boosted models are already well calibrated out of the box. At T-30, LightGBM's raw ECE is about 0.013, and both calibration methods reduce it to about 0.007. The reliability curves of raw vs calibrated predictions almost overlap on the chart — the raw probabilities are already close to honest.

The bad news: AdaBoost is not. Its probabilities are significantly overconfident. For the same flight, it outputs higher probabilities than the other models, which explains its poor Brier score.

**Critically, balanced class weights would destroy calibration.** We tried weighting the minority (late) class more heavily. It did not improve ranking (ROC-AUC was unchanged) but pushed the mean predicted probability to 0.33 against a true base rate of 0.17, and multiplied LightGBM's ECE from 0.008 to 0.159. We did not use class weights.

### 13.4 Turning probabilities into decisions (thresholds)

A model outputs a probability; a human or system needs to decide "flag this flight" or "don't flag it". The threshold determines where that line is drawn.

| Checkpoint | Operating point | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| T-30 | Best F1 (threshold 0.35) | 73.8% | 58.4% | 65.2% |
| T-30 | Flag riskiest 5% of flights | **92.9%** | 28.0% | 42.7% |
| T-30 | Flag riskiest 10% of flights | 80.9% | 48.0% | 59.6% |
| T-6 h | Best F1 (threshold 0.25) | 38.2% | 49.4% | 43.1% |
| T-6 h | Flag riskiest 5% of flights | 60.9% | 17.9% | 27.5% |
| T-6 h | Flag riskiest 10% of flights | 48.5% | 28.4% | 35.4% |

At T-30, flagging the riskiest 5% of flights produces a list where **92.9% of flagged flights are genuinely late**. That is a genuinely useful early warning. At T-6 h, the same approach gets you 60.9% — still useful, but significantly noisier.

### 13.5 Does older data help? (Time drift)

We compared two training strategies: using all available development data (the expanding window approach), versus using only the most recent 90 days. The expanding window won in every fold at both checkpoints. The improvement ranged from 0.001 to 0.011 ROC-AUC. Older data helps — flight patterns in January are still informative in November.

### 13.6 Where the models struggle (error analysis)

We ran a detailed error analysis across all models to find where predictions go wrong:

**Time of day matters enormously.** ROC-AUC at T-30 is about 0.63 at 5 a.m., rising to about 0.88 in the evening. Early morning flights are hard to predict because delays haven't had time to accumulate — the aircraft is usually rested, the airport is quiet, and there's very little to go on.

**Some airlines are harder.** Hawaiian Airlines (HA) has only 2,172 flights in the validation set and a low overall late rate — these make it statistically harder to judge. Spirit (NK) and Frontier (F9) are easier because their patterns are more consistent.

**Some airports are harder.** Miami (MIA) and Detroit (DTW) have the worst T-30 ROC-AUC among the 25 airports. EWR, MDW, and MCO are the easiest.

**The models largely fail on the same flights.** The Jaccard overlap of prediction errors between models is high — if LightGBM gets a flight wrong, the other models probably do too. This suggests that the remaining errors are genuinely hard cases, not model-specific weaknesses.

### 13.7 Efficiency — speed and size

We timed every model carefully on an idle machine, training on the November fold:

- **XGBoost (GPU)** is the fastest booster: about 24–28 seconds to train.
- **LightGBM (CPU)** is next: 60–80 seconds.
- **CatBoost (GPU)** is slower despite using the GPU: 100–200 seconds.
- **AdaBoost and scikit-learn gradient boosting** are the slowest: 700–1,060 seconds on only 400k rows.
- **Scoring one flight** takes under 1 millisecond for all models except the random forest.

For model size, the random forest is 729 MB — far larger than any other model, which is why the UI loads it lazily only on request.

We also measured permutation importance across all models — shuffling each feature and measuring the ROC-AUC drop. The rankings agree with the SHAP analysis: aircraft features dominate at T-30, while time-based schedule features dominate at T-6 h.

---

## 14. Final Test Results (The Moment of Truth)

After all choices were locked in, we trained every model on the full development data (through December 6) with tuned settings, three seeds each, and scored the 230,000+ December test flights **once**. The test run cannot be repeated.

**95% confidence intervals come from 1,000 bootstrap resamples of the test flights.**

### 14.1 T-30 (230,302 flights, 24.0% late)

| Rank | Model | Test ROC-AUC [95% CI] | PR-AUC | PR-lift | Brier | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **LightGBM** | **0.8736** [0.8717, 0.8755] | 0.7795 | 3.24 | 0.1011 | 0.8528 |
| 2 | XGBoost | 0.8735 [0.8716, 0.8754] | 0.7793 | 3.24 | 0.1013 | 0.8521 |
| 3 | CatBoost | 0.8728 [0.8710, 0.8747] | 0.7781 | 3.24 | 0.1016 | 0.8522 |
| 4 | Random forest | 0.8669 [0.8650, 0.8688] | 0.7679 | 3.20 | 0.1036 | 0.8432 |
| 5 | Gradient boosting | 0.8664 [0.8645, 0.8683] | 0.7680 | 3.20 | 0.1039 | 0.8441 |
| 6 | AdaBoost | 0.8584 [0.8564, 0.8604] | 0.7536 | 3.14 | 0.1635 | 0.8359 |
| 7 | Decision tree | 0.8576 [0.8555, 0.8596] | 0.7536 | 3.14 | 0.1057 | 0.8334 |
| 8 | Logistic regression | 0.8380 [0.8357, 0.8401] | 0.7242 | 3.01 | 0.1125 | 0.8131 |
| 9 | PCA + logistic regression | 0.8362 [0.8338, 0.8383] | 0.7215 | 3.00 | 0.1128 | 0.8111 |
| 10 | Majority baseline | 0.5000 | 0.2403 | 1.00 | 0.1847 | 0.5000 |

### 14.2 T-6 h (230,304 flights, 24.0% late)

| Rank | Model | Test ROC-AUC [95% CI] | PR-AUC | PR-lift | Brier | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **LightGBM** | **0.7469** [0.7446, 0.7494] | 0.5309 | 2.21 | 0.1558 | 0.7308 |
| 2 | XGBoost | 0.7467 [0.7444, 0.7491] | 0.5310 | 2.21 | 0.1561 | 0.7299 |
| 3 | CatBoost | 0.7411 [0.7389, 0.7434] | 0.5246 | 2.18 | 0.1581 | 0.7245 |
| 4 | Random forest | 0.7312 [0.7289, 0.7336] | 0.5111 | 2.13 | 0.1580 | 0.7166 |
| 5 | Gradient boosting | 0.7299 [0.7275, 0.7323] | 0.5114 | 2.13 | 0.1589 | 0.7160 |
| 6 | AdaBoost | 0.7211 [0.7189, 0.7234] | 0.4938 | 2.06 | 0.1766 | 0.7071 |
| 7 | Decision tree | 0.7019 [0.6992, 0.7045] | 0.4776 | 1.99 | 0.1634 | 0.6922 |
| 8 | Logistic regression | 0.6477 [0.6452, 0.6501] | 0.3825 | 1.59 | 0.1774 | 0.6465 |
| 9 | PCA + logistic regression | 0.6424 [0.6398, 0.6450] | 0.3753 | 1.56 | 0.1781 | 0.6403 |
| 10 | Majority baseline | 0.5000 | 0.2403 | 1.00 | 0.1847 | 0.5000 |

### 14.3 A note on why PR-lift is the right number to compare

The test period has 24.0% late flights. The validation months ranged from 13% to 23%. This higher base rate pushes PR-AUC up mechanically — the same model looks better in December not because it improved, but because there are more late flights to find. PR-lift (PR-AUC ÷ base rate) corrects for this and makes the comparison fair. LightGBM's PR-lift of 3.24 at T-30 means it's roughly 3× more efficient at finding late flights than random guessing.

---

## 15. The Streamlit User Interface

After completing the full analysis, we built a web application that makes the work accessible to anyone — not just people who can read code or CSV files.

The app is launched with a single command (`streamlit run ui/app.py`) and has six pages:

### Home
Headline numbers: best model, ROC-AUC at both checkpoints, number of flights tested. Three-column navigation to the main features.

### Predict a flight
This is the core of the app. There are two modes:

**Replay a real December flight** — pick any of the 230,000+ test flights by date, airline, and airport. The model runs live (not from cached results) and shows the prediction with an interactive gauge. You can then see the 25 inputs the model used, a bar chart showing which factors pushed the prediction up or down (feature contributions from the model's own tree structure), how all models compare on the same flight, how the prediction changes as the previous flight's delay varies from -30 to +120 minutes, and a comparison between the T-30 and T-6 h predictions.

**Try a hypothetical flight** — enter your own airline, route, departure time, and conditions. If you don't know something (like the weather), leave it as "unknown" and the model handles missing values gracefully. The form shows pre-filled sensible defaults for every field.

The result panel includes an interactive threshold slider with live precision/recall readouts from the validation data, and risk labels (green = below the typical late rate, orange = elevated, red = above your threshold).

### Explore the test flights
A filterable table of all December test flights. Filter by date range, airline, origin, outcome (late/on time), and model. The panel above the table shows live statistics for the filtered set: flight count, actual late rate, model's average estimate, precision, recall, and ROC-AUC. Includes a confusion matrix and a CSV download for any filtered slice.

### Compare models
Four tabs:
- **Benchmark** — the full tuned benchmark table with error bars, plus the per-fold chart showing the September/October dip
- **Before and after tuning** — side-by-side comparison of default vs tuned settings for each model
- **Cross-validation vs final test** — the chart that shows whether the CV ranking held up on December
- **Speed and size** — training time, scoring latency, and model size for each model, plus an accuracy-vs-cost scatter plot

### Analysis gallery
Eight tabs covering every extra analysis we ran:
- **Which information matters** — feature-group ablation charts for all models
- **Where models fail** — error rates, segment AUC heatmaps, error overlap between models, and hard-flight profiles
- **Feature importance** — permutation importance heatmap across all models
- **Explanations (SHAP)** — SHAP importance and dependence plots for LightGBM
- **Calibration** — reliability curves and ECE tables for the top 3 models
- **Decision threshold** — precision/recall curves and operating-point table
- **Other tests** — time drift, PCA sweep, class weights
- **EDA** — late-rate charts by month, weekday, hour, airline, airport, and weather

### Data and method
The checkpoint rule explained in plain language, an interactive timeline showing training/validation/test dates, metric definitions, and the full column audit table (filterable by role).

### About
Data sources, the models behind the app (with training dates and sizes), and a plain disclaimer that this is a course project, not a real flight-status service.

#### How the UI connects to the ML pipeline

Every prediction in the app is computed live by calling `.predict_proba()` on a saved scikit-learn pipeline. The pipeline includes all preprocessing (imputation, scaling, encoding) as the first step, so the same code path that was used for training and cross-validation is used in the UI. No separate preprocessing code exists. The models used in the UI were trained on all 3.3 million development flights (through December 6) with tuned settings — the same as the final test models.

The UI models are stored in `ui_models/`: LightGBM, XGBoost, CatBoost, logistic regression, and decision tree. The random forest (729 MB) is loaded lazily only if the user selects it. Per-flight feature contributions are available for the three boosted models using their native tree contribution APIs.

---

## 16. What We Conclude

**1. Boosted tree methods are the right tool for this problem.** LightGBM, XGBoost and CatBoost lead at both checkpoints, in cross-validation and on the untouched test month, by a consistent margin. Simple linear models are far behind, and the gap grows substantially at the 6-hour horizon.

**2. The cross-validation ranking held up on the test.** LightGBM was first at both checkpoints in CV and on the test. The only differences were swaps between very close neighbours (XGBoost and CatBoost; random forest and gradient boosting). The top-two models are within 0.0001–0.0002 ROC-AUC with almost completely overlapping confidence intervals, so we cannot genuinely claim LightGBM is better than XGBoost.

**3. Predicting early is hard for a concrete reason.** The ablation makes this precise. Half an hour before departure, the previous flight's status is the most powerful piece of information and costs 0.102 ROC-AUC when removed. Six hours before, that same information is mostly unavailable, and removing it costs only 0.001. The T-30 to T-6 h gap in performance (~0.127 ROC-AUC on the test) is not a failure of the models — it is a fundamental constraint of what information exists at each time.

**4. The probabilities are usable.** LightGBM's output is already a well-calibrated probability out of the box. A predicted 0.30 really does correspond to roughly a 30% chance of being late. This matters if you want to do anything practical with the predictions, like prioritising staff or communicating risk to passengers.

**5. Tuning gave small but consistent gains.** PCA did not help logistic regression — it only reduced the information available.

**6. The UI makes everything concrete.** Being able to pick a real December flight, watch the gauge change as the previous flight's delay increases, and see which factors drove the prediction helps clarify what the model is actually doing — far more than a table of numbers alone.

---

## 17. Limitations and Honest Caveats

- **One year, 25 airports.** The model knows 2015. Flight patterns, airline behaviour, and airport infrastructure change over time. Smaller airports are entirely missing.

- **December is unusual.** The test period coincides with holiday travel and winter weather, which explains its higher-than-typical late rate. The model never saw December during training.

- **Weather is imperfect.** It comes from one METAR station per airport, can be up to three hours old, and contains no radar, satellite, or NWP forecast data. Missing gust readings (87–90% of flights) are uninformative in the worst possible way — gusts are only reported when they're strong.

- **No crew, maintenance, or ATC data.** Many real-world delays are caused by factors we have no data on at all.

- **Statistical tests are optimistic.** The fold-and-seed pairs we use for the Wilcoxon test are not truly independent, so the p-values are smaller than they should be.

- **Training times in the CV tables are inflated** because multiple models ran on the same machine simultaneously. Only the ordering is informative.

- **CatBoost's tuned settings did not generalise.** The settings chosen on June produced a slightly lower score than the defaults across July–November (-0.002 ROC-AUC). Settings that look good on one month don't always transfer.

---

## 18. Reproducibility

All code is in the repository. Hardware used: Intel Core i9-12900K (24 threads), 62 GB RAM, NVIDIA RTX 5060 Ti (16 GB). Software: Python 3.12.16, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, Optuna 5.1.0, pandas 2.3.3, NumPy 2.1.3, SHAP 0.54.1, Streamlit (latest at build time), Plotly 7.2.0.

```bash
python verify_freeze.py          # confirm frozen data is unchanged
python -m pytest -q              # 17 automated tests
python run_cv.py                 # untuned cross-validation (resumable)
python tune.py                   # Optuna on the June fold
./run_step4.sh launch            # tuned cross-validation
python analysis/benchmark_report.py
./run_step5.sh launch            # extra analyses
python run_final.py --confirm    # the single test run (do not repeat)
streamlit run ui/app.py          # launch the user interface
```

The 17 automated tests check: no test or gap rows in development data, validation months always after their training data, preprocessing learns from training rows only, majority baseline scores exactly 0.5, search spaces build correctly, ablation conditions cover each group once, models fit on feature subsets, and the final run refuses to run without `--confirm`.

---

## Appendix A — Metrics Explained

**ROC-AUC.** The probability that a randomly chosen late flight gets a higher predicted score than a randomly chosen on-time one. 0.5 is chance; 1.0 is perfect. Measures ranking, not calibration.

**PR-AUC (average precision).** Area under the precision-recall curve. Sensitive to the rare class (late flights). Its baseline equals the late rate, so it is not comparable between months.

**PR-lift.** PR-AUC divided by the late rate. A useless model scores 1.0. This makes different months and the test period directly comparable.

**Brier score.** Mean squared error between predicted probabilities and outcomes (0 or 1). Lower is better. Penalises overconfident or miscalibrated probabilities.

**ECE (expected calibration error).** Average gap between predicted probability and observed frequency, over bins. Used in the calibration analysis.

---

## Appendix B — Column Audit Summary

Every column in the frozen files was classified as:

- **known-in-advance**: from the published timetable, never changes after publication
- **observed-by-T**: has actually happened at or before T
- **static**: a fixed property of the route or airline
- **outcome-like**: only known after the flight has operated; never an input

Excluded columns include all five delay-cause categories (70% missing for on-time flights, so even their missingness leaks the outcome), taxi time, wheels-off, air time, and arrival fields. Tail number is a bookkeeping key only. The full audit is in `column_audit.csv` and is searchable in the UI's "Data and method" page.

---

*This report reflects the complete, final state of the project: data freeze, untuned baseline, hyperparameter tuning, tuned cross-validation, eight extra analyses, one final test run, and the Streamlit user interface.*
