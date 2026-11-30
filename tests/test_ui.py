"""The interface must give the same answers as the pipeline it wraps (skipped until train_ui_models.py has been run)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ui"))
sys.path.insert(0, os.path.join(ROOT, "src"))

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "ui_models", "T30_lightgbm.joblib")), reason="run train_ui_models.py first")


def _check(ck, name, n=2000):
    from predictor import FEATURES, Predictor
    P = Predictor()
    tf = pd.read_parquet(os.path.join(ROOT, "ui_models", f"test_flights_{ck}.parquet"))
    idx = np.random.default_rng(0).choice(len(tf), size=n, replace=False)
    X = P.make_rows(tf.iloc[idx][FEATURES].to_dict("records"))
    live = P.predict(ck, name, X)
    saved = np.load(os.path.join(ROOT, "results", "final", "preds", f"{ck}_{name}_0.npy"))[idx]
    return np.abs(live - saved), np.corrcoef(live, saved)[0, 1]


@pytest.mark.parametrize("ck", ["T30", "T360"])
@pytest.mark.parametrize("name", ["lightgbm", "xgboost", "catboost", "logreg", "decision_tree"])
def test_live_prediction_matches_saved_final_prediction(ck, name):
    diff, corr = _check(ck, name)
    if name == "catboost":
        # CatBoost's GPU training is not bit-for-bit repeatable, so compare statistically (smaller than the gap between seeds)
        assert diff.mean() < 0.01 and corr > 0.999
    else:
        assert diff.max() < 2e-3


def test_what_if_row_has_the_training_dtypes():
    from predictor import FEATURES, Predictor
    X = Predictor().make_rows([{"dep_hour": 17, "dow": 1, "MONTH": 12, "AIRLINE": "UA", "ORIGIN_AIRPORT": "ORD", "DESTINATION_AIRPORT": "EWR",
                                "DISTANCE": 719, "SCHEDULED_TIME": 145.0, "prev_landed_by_T": 0}])
    assert list(X.columns) == FEATURES and X.shape == (1, 25) and X.isna().sum().sum() > 10


def test_boosted_models_explain_a_flight():
    from predictor import EXPLAINABLE, Predictor
    P = Predictor()
    tf = pd.read_parquet(os.path.join(ROOT, "ui_models", "test_flights_T30.parquet"))
    from predictor import FEATURES
    X = P.make_rows(tf.iloc[[0]][FEATURES].to_dict("records"))
    for name in EXPLAINABLE:
        c = P.contributions("T30", name, X)
        assert len(c) == 25 and np.isfinite(c.values).all()
