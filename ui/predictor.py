"""The bridge between the interface and the machine learning pipeline.

A model is a scikit-learn pipeline (preprocessing + classifier), so scoring a flight is one call: predict_proba on a table that has
the 25 feature columns. This module builds that table from what the user typed (or from a real test flight), loads the saved
models lazily (some are large), and returns probabilities and, for the boosted models, per-feature contributions.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model.data import categorical, features  # noqa: E402

UI_MODELS = os.path.join(ROOT, "ui_models")
FEATURES = features()
CATEGORICAL = categorical()
INT_COLUMNS = ["dep_hour", "dow", "MONTH", "DISTANCE", "prev_landed_by_T"]

PLAIN = {
    "dep_hour": "Scheduled departure hour", "dow": "Day of the week", "MONTH": "Month", "AIRLINE": "Airline",
    "ORIGIN_AIRPORT": "Origin airport", "DESTINATION_AIRPORT": "Destination airport", "DISTANCE": "Route distance",
    "SCHEDULED_TIME": "Scheduled flight time", "origin_sched_deps_hr": "Departures scheduled at the origin that hour",
    "turn_slack_min": "Scheduled turnaround time", "prev_landed_by_T": "Has the previous flight landed?",
    "prev_arr_delay_T": "Previous flight's arrival delay", "origin_dep_cnt_120": "Departures from the origin in the last 2 hours",
    "origin_late_rate_120": "Share of those that were late", "origin_mean_delay_120": "Their average delay",
    "wx_tmpf": "Temperature", "wx_dwpf": "Dew point", "wx_relh": "Humidity", "wx_drct": "Wind direction", "wx_sknt": "Wind speed",
    "wx_gust": "Wind gust", "wx_vsby": "Visibility", "wx_p01i": "Rain in the last hour", "wx_skyc1": "Sky cover",
    "wx_age_min": "Age of the weather report",
}
CHECKPOINT_LABEL = {"T30": "30 minutes before departure", "T360": "6 hours before departure"}
MODEL_LABEL = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "logreg": "Logistic regression",
               "decision_tree": "Decision tree", "pca_logreg": "PCA + logistic regression", "random_forest": "Random forest",
               "adaboost": "AdaBoost", "gradient_boosting": "Gradient boosting", "majority": "Majority baseline"}
EXPLAINABLE = ("lightgbm", "xgboost", "catboost")


def key(*parts):
    return "|".join(str(p) for p in parts)


class Predictor:
    def __init__(self, ui_dir=UI_MODELS):
        self.dir = ui_dir
        self._models = {}
        self._defaults = {}
        meta = os.path.join(ui_dir, "meta.json")
        self.meta = json.load(open(meta)) if os.path.exists(meta) else {"models": {}, "checkpoints": {}}

    def available(self, ck):
        names = [m["model"] for k, m in self.meta.get("models", {}).items() if m["checkpoint"] == ck and os.path.exists(self.path(ck, m["model"]))]
        order = ["lightgbm", "xgboost", "catboost", "logreg", "decision_tree"]
        return [m for m in order if m in names]

    def path(self, ck, name):
        return os.path.join(self.dir, f"{ck}_{name}.joblib")

    def model(self, ck, name):
        k = (ck, name)
        if k not in self._models:
            self._models[k] = joblib.load(self.path(ck, name))
        return self._models[k]

    def defaults(self, ck):
        if ck not in self._defaults:
            self._defaults[ck] = json.load(open(os.path.join(self.dir, f"defaults_{ck}.json")))
        return self._defaults[ck]

    def route_defaults(self, ck, origin, dest):
        d = self.defaults(ck)
        r = d["route"].get(key(origin, dest)) or d["origin_route"].get(origin) or d["median_distance_time"]
        return int(round(r[0])), int(round(r[1]))

    def hour_defaults(self, ck, origin, hour):
        d = self.defaults(ck)
        return d["hour"].get(key(origin, hour)) or d["origin_hour"].get(origin) or {}

    def weather_defaults(self, ck, origin, month):
        d = self.defaults(ck)
        w = dict(d["weather"].get(key(origin, month)) or d["origin_weather"].get(origin) or {})
        w["wx_skyc1"] = d["sky"].get(origin)
        return w

    def make_rows(self, rows):
        """A table with the 25 feature columns in the dtypes the pipelines were trained on."""
        df = pd.DataFrame(rows).reindex(columns=FEATURES)
        for c in FEATURES:
            if c in CATEGORICAL:
                s = df[c].astype(object)
                df[c] = s.where(s.notna(), np.nan)
            elif c in INT_COLUMNS:
                df[c] = df[c].astype("int64")
            else:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        return df

    def predict(self, ck, name, X):
        return self.model(ck, name).predict_proba(X)[:, 1]

    def contributions(self, ck, name, X):
        """Per-feature push on the log-odds of LATE for ONE flight (boosted models only), as a Series, else None."""
        if name not in EXPLAINABLE:
            return None
        pipe = self.model(ck, name)
        Xt = pipe[:-1].transform(X)
        clf = pipe.named_steps["clf"]
        if name == "lightgbm":
            c = clf.predict(Xt, pred_contrib=True)[:, :-1]
        elif name == "xgboost":
            import xgboost as xgb
            c = clf.get_booster().predict(xgb.DMatrix(Xt, enable_categorical=True), pred_contribs=True)[:, :-1]
        else:
            from catboost import Pool
            c = clf.get_feature_importance(Pool(Xt, cat_features=CATEGORICAL), type="ShapValues")[:, :-1]
        return pd.Series(c[0], index=list(Xt.columns))
