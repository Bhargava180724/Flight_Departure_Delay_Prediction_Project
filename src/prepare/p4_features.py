# Rule: a feature may only use information known at or before T.
# The input table still contains cancelled flights (needed for the schedule counts).

import numpy as np
import pandas as pd

from . import config as C

def add_airport_load(d, W=C.LOAD_WINDOW_MIN):
    # Count / late-rate / mean delay of flights from the same origin whose
    # ACTUAL departure was at or before T, within the last W minutes.
    # Any flight with a recorded actual departure counts, including the few cancelled
    # flights that pushed back before being cancelled. A flight never counts itself,
    # because its own departure is after T (flights that left before T are dropped in P6).
    n = len(d)
    cnt = np.zeros(n)
    late = np.full(n, np.nan)
    mean = np.full(n, np.nan)
    dep, Tt, dl = d.actual_dep_utc.values, d["T"].values, d.DEPARTURE_DELAY.values
    for _, pos in d.groupby("ORIGIN_AIRPORT").indices.items():
        o = pos[~np.isnat(dep[pos])]
        # operated flights only
        o = o[np.argsort(dep[o])]
        cl = np.r_[0, np.cumsum(dl[o] >= 15)]
        cd = np.r_[0, np.cumsum(dl[o])]
        hi = np.searchsorted(dep[o], Tt[pos], side="right")
        lo = np.searchsorted(dep[o], Tt[pos] - np.timedelta64(W, "m"), side="right")
        c = hi - lo
        cnt[pos] = c
        ok = c > 0
        late[pos] = np.where(ok, (cl[hi] - cl[lo]) / np.maximum(c, 1), np.nan)
        mean[pos] = np.where(ok, (cd[hi] - cd[lo]) / np.maximum(c, 1), np.nan)
    d[f"origin_dep_cnt_{W}"] = cnt
    d[f"origin_late_rate_{W}"] = late
    d[f"origin_mean_delay_{W}"] = mean
    return d


def build(full, lead_min):
    # All P4 features for one checkpoint T = scheduled departure - lead_min.
    d = full.copy()
    d["T"] = d.sched_dep_utc - pd.Timedelta(minutes=lead_min)

    # schedule features (cancelled flights intentionally still present)
    d["origin_sched_deps_hr"] = d.groupby(
        ["ORIGIN_AIRPORT", d.sched_dep_utc.dt.floor("h")]
    )["FLIGHT_NUMBER"].transform("size")

    # aircraft features
    d = d.sort_values(["TAIL_NUMBER", "sched_dep_utc"]).reset_index(drop=True)
    g = d.groupby("TAIL_NUMBER", sort=False)
    d["turn_slack_min"] = (d.sched_dep_utc - g["sched_arr_utc"].shift()).dt.total_seconds() / 60
    landed = g["actual_arr_utc"].shift() <= d["T"]        # NaT compares False
    d["prev_landed_by_T"] = landed.astype(int)
    d["prev_arr_delay_T"] = g["ARRIVAL_DELAY"].shift().where(landed)

    # airport-load features
    d = add_airport_load(d)

    # calendar
    d["dep_hour"] = d.sched_dep_local.dt.hour
    d["dow"] = d.sched_dep_local.dt.dayofweek
    return d
