# User interface

A Streamlit app on top of the project's saved models and results.

## Start it

```
python train_ui_models.py        # once: trains the interface's models on all development flights and writes ui_models/
streamlit run ui/app.py          # then open http://localhost:8501
```

On the remote server, forward the port first: `ssh -L 8501:localhost:8501 user35@172.16.121.68`.

## Screens

| Screen | What it does |
| --- | --- |
| Home | Headline results and links |
| Predict a flight | Replay a real December flight, or describe your own; chance of a late departure, risk band, why, model and checkpoint comparison, sensitivity curve |
| Explore flights | Filter the 230,000 test flights; live accuracy totals; CSV download |
| Compare models | Benchmark, tuning gains, cross-validation against test, speed and size |
| Analysis | The extra analyses with charts |
| Data and method | Checkpoint rule, time split, metrics, column audit |
| About | Team, citations, models behind the page |

## How it connects to the pipeline

`ui/predictor.py` builds the 25 feature columns from the form (or from a real test flight) and calls `predict_proba` on the saved
scikit-learn pipeline (preprocessing + model). Nothing is re-implemented. The test flights are never used for training or tuning.
Files: `ui_models/*.joblib` (git-ignored, large), `defaults_<ckpt>.json` (typical values for the what-if form),
`test_flights_<ckpt>.parquet` (the December flights), `meta.json`.
