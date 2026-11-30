"""One-off: train the models the user interface loads, plus the small tables it needs.

    python train_ui_models.py [--checkpoints T30 T360] [--models lightgbm xgboost catboost logreg decision_tree]

Same recipe as the final test run: ALL development flights (up to 6 December), the tuned parameters from
configs/best_params_<ckpt>.json, seed 0. The test period is never used for training or tuning. Output (ui_models/):
  <ckpt>_<model>.joblib      the fitted pipeline (preprocessing + model). XGBoost and CatBoost are switched to CPU
                             prediction, so the interface works on a machine without a GPU. (git-ignored: large)
  defaults_<ckpt>.json       typical values from development data, used to pre-fill the what-if form
  test_flights_<ckpt>.parquet  the December 8-31 flights (25 features, label, delay) for the "replay a real flight" screen.
                             Rows are in the same order as results/final/test_predictions_<ckpt>.csv
  meta.json                  what each model was trained on, when, and the thresholds the interface uses
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model.config import cfg  # noqa: E402
from model.data import Xy, categorical, checkpoints, features, load  # noqa: E402
from model.models import build, train_subsample  # noqa: E402

OUT = os.path.join(ROOT, "ui_models")
DEFAULT_MODELS = ["lightgbm", "xgboost", "catboost", "logreg", "decision_tree"]
WEATHER = ["wx_tmpf", "wx_dwpf", "wx_relh", "wx_drct", "wx_sknt", "wx_gust", "wx_vsby", "wx_p01i", "wx_age_min"]
LOAD = ["origin_dep_cnt_120", "origin_late_rate_120", "origin_mean_delay_120"]


def key(*parts):
    return "|".join(str(p) for p in parts)


def build_defaults(d):
    """Typical values from development data (medians), so the what-if form needs almost no typing."""
    d = d.copy()
    out = {"airlines": sorted(d.AIRLINE.dropna().unique()), "origins": sorted(d.ORIGIN_AIRPORT.dropna().unique()),
           "destinations": sorted(d.DESTINATION_AIRPORT.dropna().unique())}
    r = d.groupby(["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"])[["DISTANCE", "SCHEDULED_TIME"]].median().dropna()
    out["route"] = {key(o, t): [float(a), float(b)] for (o, t), (a, b) in r.iterrows()}
    o = d.groupby("ORIGIN_AIRPORT")[["DISTANCE", "SCHEDULED_TIME"]].median()
    out["origin_route"] = {k: [float(a), float(b)] for k, (a, b) in o.iterrows()}
    out["median_distance_time"] = [float(d.DISTANCE.median()), float(d.SCHEDULED_TIME.median())]
    h = d.groupby(["ORIGIN_AIRPORT", "dep_hour"])[["origin_sched_deps_hr", "turn_slack_min"] + LOAD].median()
    out["hour"] = {key(o_, hr): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for (o_, hr), row in h.iterrows()}
    ho = d.groupby("ORIGIN_AIRPORT")[["origin_sched_deps_hr", "turn_slack_min"] + LOAD].median()
    out["origin_hour"] = {k: {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in ho.iterrows()}
    w = d.groupby(["ORIGIN_AIRPORT", "MONTH"])[WEATHER].median()
    out["weather"] = {key(o_, m): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for (o_, m), row in w.iterrows()}
    wo = d.groupby("ORIGIN_AIRPORT")[WEATHER].median()
    out["origin_weather"] = {k: {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in wo.iterrows()}
    sky = d.groupby("ORIGIN_AIRPORT").wx_skyc1.agg(lambda s: s.mode().iloc[0] if s.notna().any() else None)
    out["sky"] = {k: v for k, v in sky.items()}
    out["sky_values"] = sorted(d.wx_skyc1.dropna().unique())
    out["dev_late_rate"] = float(d.LATE.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--skip-models", action="store_true", help="only write the defaults and test-flight tables")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seed = cfg()["analysis"]["seed"]
    meta_path = os.path.join(OUT, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"models": {}}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    ops = pd.read_csv(os.path.join(ROOT, "results", "analysis", "operating_points.csv"))
    for ck in a.checkpoints or checkpoints():
        d = load(ck, extra_cols=("DEPARTURE_DELAY",))
        X, y = Xy(d)
        with open(os.path.join(OUT, f"defaults_{ck}.json"), "w") as f:
            json.dump(build_defaults(d), f)
        t = load(ck, final=True, extra_cols=("DEPARTURE_DELAY",))
        t = t[t.split == "test"].reset_index(drop=True)
        t[features() + ["LATE", "DEPARTURE_DELAY", "sched_dep_utc"]].to_parquet(os.path.join(OUT, f"test_flights_{ck}.parquet"))
        best_f1 = float(ops[(ops.checkpoint == ck) & ops.operating_point.str.startswith("max F1")].threshold.iloc[0])
        meta.setdefault("checkpoints", {})[ck] = {"train_rows": int(len(d)), "train_from": str(d.sched_dep_utc.min()),
                                                  "train_to": str(d.sched_dep_utc.max()), "dev_late_rate": float(y.mean()),
                                                  "best_f1_threshold": best_f1, "test_rows": int(len(t)),
                                                  "test_late_rate": float(t.LATE.mean())}
        print(f"{ck}: {len(d):,} development flights, {len(t):,} test flights for the replay screen", flush=True)
        if a.skip_models:
            continue
        params = json.load(open(os.path.join(ROOT, cfg()["tuning"]["best_params_pattern"].format(checkpoint=ck))))
        for name in a.models:
            tr = np.arange(len(d))
            pipe = build(name, seed=seed, params=params.get(name, {}))
            t0 = time.perf_counter()
            pipe.fit(X.iloc[tr], y[tr])
            fit_s = time.perf_counter() - t0
            clf = pipe.named_steps["clf"]
            if name == "xgboost":
                clf.set_params(device="cpu")
            if name == "catboost":
                try:
                    clf.set_params(task_type="CPU")
                except Exception as e:  # prediction does not need the GPU either way
                    print("  note: could not switch CatBoost to CPU:", e)
            path = os.path.join(OUT, f"{ck}_{name}.joblib")
            joblib.dump(pipe, path)
            meta["models"][f"{ck}_{name}"] = {"checkpoint": ck, "model": name, "fit_seconds": round(fit_s, 1), "train_rows": int(len(d)),
                                              "seed": seed, "size_mb": round(os.path.getsize(path) / 1e6, 1),
                                              "trained_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git}
            print(f"  {ck} {name:14s} trained in {fit_s:6.1f}s -> {os.path.relpath(path, ROOT)} ({meta['models'][f'{ck}_{name}']['size_mb']} MB)", flush=True)
            json.dump(meta, open(meta_path, "w"), indent=2)
    json.dump(meta, open(meta_path, "w"), indent=2)


if __name__ == "__main__":
    main()
