"""Run the whole preparation phase (P1-P10) and write the frozen data-v1 files.

Usage (Kaggle notebook or local):
    python run_prepare.py --raw-dir /kaggle/input/datasets/aakashattuluri/ml-fddp-data \
                        --out-dir data --weather-dir weather

Weather is downloaded only if weather/batch_*.csv are missing (needs internet).
Evidence for the report (P1-P8 checks) is written to results/prep/.
Needs ~16 GB RAM: the full 5.8M-row table is held twice (one copy per checkpoint).
"""
import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from prepare import config as C                                       # noqa: E402
from prepare.p1_profile import load_raw, profile                      # noqa: E402
from prepare.p1b_airport_ids import map_numeric_ids, choose_subset    # noqa: E402
from prepare.timezones import assign_timezones, validate_january      # noqa: E402
from prepare.p3_utc_label import build_base, utc_spot_check           # noqa: E402
from prepare.p4_features import build                                 # noqa: E402
from prepare.p2_weather import download_weather, coverage             # noqa: E402
from prepare.p5_weather_join import load_weather, join_wx, missing_weather_by_airport  # noqa: E402
from prepare.p6_p7_filter_split import finalize, add_split, fold_table  # noqa: E402
from prepare.p8_checks import run_all                                 # noqa: E402
from prepare.p9_p10_freeze import freeze                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=C.RAW_DIR)
    ap.add_argument("--out-dir", default=C.OUT_DIR)
    ap.add_argument("--weather-dir", default=C.WEATHER_DIR)
    ap.add_argument("--evidence-dir", default="results/prep")
    ap.add_argument("--wx-download-date", default="2026-11-26")
    ap.add_argument("--no-lock", action="store_true", help="do not set the output files read-only")
    a = ap.parse_args()
    os.makedirs(a.evidence_dir, exist_ok=True)
    ev = lambda name: os.path.join(a.evidence_dir, name)          # noqa: E731

    print("\n===== P1  profile")
    flights, airports, _ = load_raw(a.raw_dir)
    profile(flights, airports, out_dir=a.out_dir)

    print("\n===== P1b numeric airport IDs + subset")
    flights, id2iata, bad = map_numeric_ids(flights, airports)
    subset = choose_subset(flights, bad)
    with open(ev("airport_id_map.json"), "w") as f:
        json.dump({"id2iata": id2iata, "rows_unmapped": int(bad.sum()), "subset": subset}, f, indent=2)

    print("\n===== time zones")
    code2tz = assign_timezones(airports)
    with open(ev("tz_validation.json"), "w") as f:
        json.dump(validate_january(flights, code2tz), f, indent=2)

    print("\n===== P3  UTC times + label")
    df, info = build_base(flights, code2tz)
    del flights
    gc.collect()
    utc_spot_check(df).to_csv(ev("utc_spot_check.csv"), index=False)
    with open(ev("p3_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print("\n===== P4  checkpoint-safe features")
    d30 = build(df, C.CHECKPOINTS["T30"])
    d360 = build(df, C.CHECKPOINTS["T360"])

    print("\n===== P2  weather download + coverage")
    download_weather(subset, a.weather_dir)
    coverage(subset, a.weather_dir).to_csv(ev("weather_coverage.csv"))

    print("\n===== P5  weather join")
    wx = load_weather(a.weather_dir)
    d30, d360 = join_wx(d30, wx), join_wx(d360, wx)
    del wx
    gc.collect()
    missing_weather_by_airport(d30, subset).to_csv(ev("weather_missing_T30.csv"))
    missing_weather_by_airport(d360, subset).to_csv(ev("weather_missing_T360.csv"))

    print("\n===== P6  filters  /  P7  splits")
    d30, wf30 = finalize(d30, subset)
    d360, wf360 = finalize(d360, subset)
    print(json.dumps({"T30": wf30, "T360": wf360}, indent=2))
    d30, d360 = add_split(d30), add_split(d360)
    fold_table(d30).to_csv(ev("folds_T30.csv"), index=False)
    fold_table(d360).to_csv(ev("folds_T360.csv"), index=False)

    print("\n===== P8  leakage tests")
    p8 = run_all(df, d30, d360)
    with open(ev("p8_checks.json"), "w") as f:
        json.dump(p8, f, indent=2)

    print("\n===== P9/P10 audit + freeze")
    freeze(d30, d360, wf30, wf360, subset, p8["cancelled_with_departure_time"],
        out_dir=a.out_dir, wx_download_date=a.wx_download_date, lock=not a.no_lock)


if __name__ == "__main__":
    main()
