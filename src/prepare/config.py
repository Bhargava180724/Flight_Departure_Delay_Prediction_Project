# Constants shared by every preparation step (P1-P10).
# These are the exact values used to build data-v1. Changing any of them
# produces a different dataset, which must then be released as data-v2.

import pandas as pd

# paths (override from the command line in run_prepare.py)
RAW_DIR = "/kaggle/input/datasets/aakashattuluri/ml-fddp-data"   # flights/airports/airlines.csv
OUT_DIR = "data"                                                 # frozen files are written here
WEATHER_DIR = "weather"                                          # IEM batch_*.csv files

# P1: subset
TOP_N = 25                       # busiest origin airports kept for modelling

# P1b: October numeric airport IDs
ID_MATCH_KEY = ["AIRLINE", "FLIGHT_NUMBER", "SCHEDULED_DEPARTURE",
                "SCHEDULED_ARRIVAL", "DISTANCE"]
ID_MIN_SHARE = 0.8               # minimum majority-vote share to accept a mapping

# P4: checkpoints
CHECKPOINTS = {"T30": 30, "T360": 360}   # lead time in minutes before scheduled departure
LOAD_WINDOW_MIN = 120                    # airport-load look-back window

# P2 / P5: weather
WX_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
WX_FIELDS = ["tmpf", "dwpf", "relh", "drct", "sknt", "gust", "vsby", "p01i", "skyc1"]
WX_START, WX_END = "2014-12-30T00:00:00Z", "2016-01-02T00:00:00Z"
WX_BATCH = 10                            # stations per request
WX_TOLERANCE = pd.Timedelta("3h")        # as-of join: oldest observation allowed

# P7: splits
TEST_START = pd.Timestamp("2015-12-08", tz="UTC")
GAP = pd.Timedelta(days=1)
FOLDS = {m: (pd.Timestamp(f"2015-{m:02d}-01", tz="UTC"),
            pd.Timestamp(f"2015-{m + 1:02d}-01", tz="UTC")) for m in range(7, 12)}

# feature whitelist
FEATURES = ["dep_hour", "dow", "MONTH", "AIRLINE", "ORIGIN_AIRPORT",
            "DESTINATION_AIRPORT", "DISTANCE", "SCHEDULED_TIME",
            "origin_sched_deps_hr", "turn_slack_min",
            "prev_landed_by_T", "prev_arr_delay_T",
            "origin_dep_cnt_120", "origin_late_rate_120", "origin_mean_delay_120",
            *["wx_" + c for c in WX_FIELDS], "wx_age_min"]
CATEGORICAL = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "wx_skyc1"]

# kept in the frozen files for bookkeeping and post-hoc analysis, never as inputs
KEEP_EXTRA = ["LATE", "split", "sched_dep_utc", "T", "TAIL_NUMBER", "DEPARTURE_DELAY",
            "DIVERTED", "AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY",
            "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]

# columns that must never be model inputs
FORBIDDEN = ["TAXI_OUT", "WHEELS_OFF", "AIR_TIME", "ELAPSED_TIME", "WHEELS_ON", "TAXI_IN",
            "DEPARTURE_TIME", "ARRIVAL_TIME", "ARRIVAL_DELAY", "CANCELLED", "DIVERTED",
            "CANCELLATION_REASON", "AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY",
            "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY", "DEPARTURE_DELAY", "LATE",
            "actual_dep_utc", "actual_arr_utc"]