# Flight Departure Delay Prediction

A machine-learning system that, at a checkpoint **T** before a flight's scheduled departure, predicts
whether the flight will leave the gate **at least 15 minutes late**, using only information known at T.

* **Data:** US DOT/BTS On-Time Performance 2015 (Kaggle copy `aakashattuluri/ml-fddp-data`) plus
  METAR weather from the Iowa Environmental Mesonet (IEM) ASOS archive.
* **Checkpoints:** T-30 min and T-6 h (same pipeline for both).
* **Subset:** the 25 busiest origin airports.
* **Split:** time only. Test starts **2015-12-08 00:00 UTC** (230,302 flights at T-30, 230,304 at T-360),
  after a 1-day gap. Rolling validation folds Jul–Nov 2015.

## Frozen dataset (data-v1)

| File | Content |
|---|---|
| `features_T30.parquet`, `features_T360.parquet` | One row per modelled flight: 25 whitelisted features, `LATE`, `split`, bookkeeping and post-hoc columns |
| `feature_spec.json` | Ordered feature list, categorical columns, dtypes |
| `split_manifest.json` | Test start, gap, counts per split, fold boundaries |
| `column_audit.csv` | Every column, its type (known-in-advance / observed-by-T / static / outcome-like) and justification |
| `data_manifest.json` | SHA-256 of every file, row-count waterfall, sources, library versions |
| `profile.json` | P1 full-file profile |
| `weather/batch_*.csv` | Raw IEM weather as downloaded |

**Rules after the freeze:** modelling code only reads these files. Any change creates `data-v2` and
every model is rerun. Test rows (`split == "test"`) are used once, for the final numbers.

Check the files are intact:

```
python verify_freeze.py
```

## Rebuild the dataset

```
pip install -r requirements.txt
python run_prepare.py --raw-dir <folder with flights.csv, airports.csv, airlines.csv> --out-dir data --weather-dir weather
```

Needs about 16 GB RAM (it was run on Kaggle). Evidence for the report (time-zone validation, UTC spot
check, weather coverage, fold sizes, P8 leakage tests) is written to `results/prep/`.

| Step | Module | What it does |
|---|---|---|
| P1 | `src/prepare/p1_profile.py` | Load the full file, monthly profile, base rate |
| P1b | `src/prepare/p1b_airport_ids.py` | Map October's numeric airport IDs to IATA codes (Sep/Nov flight matching, majority vote ≥ 0.8); choose top-25 origins |
| — | `src/prepare/timezones.py` | Time zone per airport (state default + overrides), validated on January schedules |
| P3 | `src/prepare/p3_utc_label.py` | Wrap-safe local→UTC times, actual times from delays, `LATE` label |
| P4 | `src/prepare/p4_features.py` | Schedule, aircraft (previous leg, only if landed by T) and airport-load (last 120 min before T) features |
| P2 | `src/prepare/p2_weather.py` | Download IEM METAR in batches of 10 stations, coverage table |
| P5 | `src/prepare/p5_weather_join.py` | Backward as-of join on T, 3 h tolerance, `wx_age_min` |
| P6/P7 | `src/prepare/p6_p7_filter_split.py` | Row filters with waterfall, dev/gap/test tags, rolling folds |
| P8 | `src/prepare/p8_checks.py` | Brute-force recount, previous-leg check, `wx_age_min ≥ 0`, forbidden columns, single-feature screen, T-30 > T-360 |
| P9/P10 | `src/prepare/p9_p10_freeze.py` | Column audit, frozen files, checksums, read-only |

### Row-count notes

`flights.csv` has 5,819,079 rows. 2,473 October rows whose airport IDs could not be mapped are dropped
(P3), and 11 rows whose local time does not exist or is ambiguous at a daylight-saving change get no UTC
time and are dropped at the weather join (P5). That leaves the 5,816,595 rows at the start of the
P6 waterfall in `data_manifest.json`.

## Sources

* Bureau of Transportation Statistics, *Airline On-Time Performance Data*, 2015. Obtained via Kaggle.
* Iowa Environmental Mesonet, ASOS/METAR archive, https://mesonet.agron.iastate.edu/request/download.phtml,
  downloaded 2026-11-26.
