# User interface design guide: Flight Departure Delay Prediction

Purpose of this document: describe, before anything is built, what the interface should do, how it connects to the machine learning pipeline, what each screen looks like, and how we will check that it meets the marking scheme.

## 1. What the marking scheme asks for

The scheme says a working user interface is mandatory, and gives the 2 "additional development" marks for it. It must:

1. Let users interact with the project and see predictions, outputs or results.
2. Be connected to the real machine learning pipeline (not a mock-up or a set of screenshots).
3. Be judged on functionality and completeness, how well it uses the models, usability and presentation, and extra features beyond the basics.

So the design aims at three things: a live prediction a person can try in under a minute, clear access to every result we produced, and a few extras that show effort.

## 2. Who will use it, and what they want

| User | What they want to do |
| --- | --- |
| An examiner during the demonstration | See the system predict a flight, change an input, and see the answer change. Compare models. Find the results behind a claim in the report. |
| A team member in the viva | Open any result quickly and explain it |
| A curious passenger or dispatcher (the imagined real user) | "Will my flight be late?" in plain words, with a reason |

Keep the language plain. Every number shown should have a short explanation next to it.

## 3. Recommended technology

| Option | Verdict |
| --- | --- |
| **Streamlit** | **Recommended.** Pure Python, so it calls the saved models directly (strongest "integration" story), quick to build, built-in widgets for forms, tables, tabs and downloads. It is not installed on the server yet and would be added with `pip install streamlit` (pick a version published at least a week ago). |
| Gradio | Also quick, but weaker for multi-page dashboards |
| Flask + HTML/JavaScript | More control, but much more code and more risk |

Plotly (7.2.0) and joblib are already installed, and matplotlib charts we already made can be shown as images. The server is remote, so the app can be viewed either through an SSH port forward (`ssh -L 8501:localhost:8501 user35@172.16.121.68`) or, inside this tool, through the browser preview.

## 4. How the interface connects to the pipeline

```
 user input  ->  build the 25 features  ->  saved model pipeline  ->  probability  ->  risk label + explanation
 (form / pick)    (same columns as the       (preprocessing +          (0 to 1)        (threshold, feature
                   frozen data)               classifier, joblib)                        contributions)
```

Facts the design relies on:

- Every trained model is a scikit-learn **pipeline** (preprocessing then classifier), so one call, `predict_proba`, on a table with the 25 feature columns gives a probability. No separate preprocessing code is needed.
- 20 fitted pipelines already exist in `results/models/` (10 models × 2 checkpoints, 1.9 GB in total). They were trained on the training rows of the November fold (all flights before 31 October). For the demonstration, a better choice is to train the chosen few on **all development data (to 6 December)**, the same as the final test models, and save them as `ui_models/`. This is a one-off script and does not touch the test period.
- The random forest file is 729 MB, so the interface should load models **lazily and only when selected**, keep them in memory afterwards, and by default offer the fast ones (LightGBM, XGBoost, CatBoost, logistic regression).
- Pre-computed outputs already exist and need no model: the 230,302 and 230,304 test-flight predictions (`results/final/test_predictions_*.csv`), the benchmark tables, and all charts.

## 5. Screens (navigation across the top or in a left sidebar)

### Screen 1: Home

A one-paragraph explanation of the problem, a two-button choice ("Predict a flight" / "Explore results"), and four headline numbers: best model, ROC-AUC at T-30 (0.874 on the test month) and at T-6 h (0.747), and the number of flights tested.

```
+------------------------------------------------------------------+
|  Flight Departure Delay Predictor                                |
|  Will this flight leave 15 or more minutes late?                 |
|                                                                  |
|  [ Predict a flight ]   [ Explore flights ]   [ Compare models ] |
|                                                                  |
|  Best model: LightGBM   T-30 ROC-AUC 0.874   T-6h ROC-AUC 0.747  |
|  Tested on 230,302 real flights (Dec 8-31, 2015)                 |
+------------------------------------------------------------------+
```

### Screen 2: Predict a flight (the core of the project)

Left column: inputs. Right column: result. Two ways to fill the form:

- **Start from a real flight** (a drop-down of test-period flights: airline, route, date, hour) which pre-fills everything, and also shows what really happened.
- **Or type your own** (a "what-if" flight).

Inputs, in plain words (all are among the 25 features):

| Section | Fields |
| --- | --- |
| Flight | Checkpoint (30 minutes or 6 hours before), date, scheduled hour, airline, origin, destination, distance and scheduled flight time (pre-filled from the route when possible) |
| The aircraft | "Has the aircraft's previous flight landed yet?" (yes/no) and, if yes, "How late was it?" (a slider from -30 to +120 minutes) |
| The airport right now | Departures in the last 2 hours, share of them that were late |
| Weather | Visibility, wind speed, rain, temperature (optional, "leave blank if unknown") |

Fields left blank are sent as missing values, which the models handle; the result box says how many fields were filled in. Derived fields (hour, day of week, month) come from the date, not from the user.

Output panel:

```
+------------------------------------------------+
|  Chance this flight leaves 15+ min late        |
|                                                |
|        [ gauge / progress bar ]  42 %          |
|        HIGH RISK    (above the 35 % line)      |
|                                                |
|  Model: [LightGBM v]   Threshold: [----o--] 0.35|
|  What pushed it up:   previous flight 40 min late (+), evening (+)  |
|  What pushed it down: low airport delays (-)    |
|                                                |
|  All models agree?  [bar chart: 10 models]      |
|  Actually happened: LATE (for real flights)     |
+------------------------------------------------+
```

Behaviour:

- **Risk bands** use our own operating points, not arbitrary numbers: low below the overall late rate, elevated up to the best-F1 threshold (0.35 at T-30, 0.25 at T-6 h), high above it. The threshold slider shows live precision and recall for that choice (from the threshold tables we already produced).
- **Explanation:** for LightGBM, XGBoost and CatBoost the libraries return per-feature contributions directly, so the "what pushed it up or down" list is cheap. For other models, show the permutation-importance ranking instead.
- **Model comparison:** one bar chart with all models' probabilities for the same flight, so the examiner can see agreement and disagreement.
- **Sensitivity curve (extra):** a small chart "probability as the previous flight's delay changes from -30 to +120 minutes", which makes the key finding of the project visible.
- **T-30 against T-6 h (extra):** a toggle that runs the same flight at both checkpoints, showing why the early prediction is less certain.

### Screen 3: Explore the test flights

A table of the real test flights, with filters for date range, airline, origin, hour and whether the flight was late. Columns: flight details, actual outcome, and the predicted probability for the chosen model. Above the table, live totals for the filtered set: number of flights, actual late rate, predicted late rate, ROC-AUC (when both outcomes exist), and a small confusion matrix at the chosen threshold. A download button exports the filtered rows as CSV.

```
+--------------------------------------------------------------+
| Filters: date [Dec 8 - Dec 31]  airline [All]  origin [ATL]  |
|          hour [0-23]  model [LightGBM]  threshold [0.35]     |
+--------------------------------------------------------------+
| Flights 7,412   Actual late 23.1%   Predicted late 20.9%     |
| ROC-AUC 0.87    Precision 0.73   Recall 0.58                 |
+--------------------------------------------------------------+
|  time          airline  from  to   actual   p(late)          |
|  Dec 8 00:00   DL       DCA   ATL  on time  0.05             |
|  Dec 8 00:00   UA       ORD   EWR  LATE     0.47             |
+--------------------------------------------------------------+
|  [Download CSV]                                              |
+--------------------------------------------------------------+
```

### Screen 4: Compare models

Pick the checkpoint and a metric (ROC-AUC, PR-AUC, PR-lift, Brier score). Show the benchmark table (tuned), the bar chart with error bars, the "before and after tuning" chart, the month-by-month chart, and the cross-validation against test chart. A second tab shows model efficiency: training time, scoring time and size for each model, with the accuracy-against-cost scatter plot, so a visitor can pick "fast" or "accurate" models.

### Screen 5: Analysis gallery

One tab per extra analysis, each with the chart, a two-sentence "what this tells us", and a link to the data file: feature ablation, error analysis across models, permutation importance, SHAP, calibration, thresholds, time drift, PCA sweep, class weights, and the EDA charts. This is the place that shows the examiner the effort.

### Screen 6: Data and method

The column audit table (searchable), the split diagram (training, gap, test dates), how each metric is defined, and the limitations list.

### Screen 7: About

Team names and roles, dataset citations and licences, the repository link, and a plain disclaimer: this is a course project built on 2015 data and is not a real flight-status service.

## 6. Visual and usability guidelines

- **Colours:** a calm blue for neutral information and orange or red only for "late". Use the same colours in every chart. Keep contrast high enough to read on a projector.
- **Wording:** "chance of leaving 15+ minutes late", not "positive class probability". Show percentages in the main answer and probabilities (0 to 1) only in tables.
- **Defaults:** the form should work with one click: sensible pre-filled values (the typical flight) so the first prediction needs no typing.
- **Explain, don't just show:** a small "?" tooltip beside the threshold, each metric and each risk band.
- **Feedback:** a spinner while a big model loads (first use), the response time shown ("scored in 12 ms"), and friendly messages for impossible inputs (for example origin equal to destination).
- **Consistency:** the same checkpoint and model selection carry over between screens.
- **Accessibility:** do not rely on colour alone (always print the word "HIGH RISK"), and keep font sizes readable.

## 7. Suggested file layout

```
ui/
  app.py                  entry point, navigation, shared sidebar
  predictor.py            loads pipelines lazily, builds the 25-feature row, returns probability and contributions
  data_access.py          cached loading of test predictions, benchmark tables, thresholds, charts
  pages/
    1_Predict.py
    2_Explore.py
    3_Compare.py
    4_Analysis.py
    5_Data_and_method.py
    6_About.py
  assets/                 logo, small helper images
  README.md               how to start it
train_ui_models.py        one-off: train the few chosen models on all development data and save them
```

Starting it will be a single command, `streamlit run ui/app.py`, documented in `ui/README.md` and in the report.

## 8. Build order

1. Train and save the demonstration models on all development data (LightGBM, XGBoost, CatBoost, logistic regression, and optionally the decision tree). Record the training dates in a small JSON file that the interface shows.
2. Write the predictor wrapper and test that it reproduces the saved test predictions for a few flights (this is the integration proof).
3. Build the Predict screen first, then Explore, then Compare, then the gallery and the two information screens.
4. Add the extras: sensitivity curve, checkpoint toggle, threshold slider with live precision and recall, CSV upload for batch prediction.
5. Test against the checklist in section 9, and rehearse the demonstration.

## 9. Acceptance checklist (mapped to the marking criteria)

| Criterion | What proves it |
| --- | --- |
| Functionality and completeness | Every screen loads without errors; each button and filter does something; the CSV download opens correctly |
| Integration with the models | Changing any input changes the probability; the interface gives the same probability as the pipeline for a given flight (verified for several flights against `test_predictions_*.csv`); the model and checkpoint selector really switch models |
| Usability and presentation | A new user can get a prediction in under a minute without instructions; every metric has a one-line explanation; no raw error messages are shown |
| Extras beyond the basics | Sensitivity curve, T-30 against T-6 h comparison, live threshold slider, batch upload, efficiency view, analysis gallery |

## 10. Risks and how the design handles them

| Risk | Handling |
| --- | --- |
| A user types unrealistic combinations | Reasonable limits on every field, and a visible note when a value is far outside the data we trained on |
| Large models are slow to load | Lazy loading, a spinner, and fast models as the default |
| Users read the percentage as a guarantee | A line under the result: "This is an estimate from 2015 patterns, not a guarantee." |
| The demonstration machine has no internet or no GPU | The models used in the interface run on the CPU, and all the pre-computed results are local files |
| Time runs out | Build in the order above; the Predict screen alone already satisfies "functional and integrated", and the other screens are additions |
