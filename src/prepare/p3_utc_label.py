# Cancelled flights are KEPT in the returned table: the schedule-based features in P4
# need them (at T nobody knew they would be cancelled). They are dropped in P6.

import pandas as pd

COLS = ["YEAR", "MONTH", "DAY", "DAY_OF_WEEK", "AIRLINE", "FLIGHT_NUMBER", "TAIL_NUMBER",
        "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE", "SCHEDULED_TIME",
        "SCHEDULED_ARRIVAL", "DISTANCE", "DEPARTURE_DELAY", "ARRIVAL_DELAY",
        "DIVERTED", "CANCELLED",
        "AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY",
        "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]


def build_base(flights, code2tz):
    # Return (df, info). df has sched/actual UTC times and LATE for every row.
    # 1) keep needed columns; drop rows whose airport could not be mapped
    #    (the 2,473 October rows left over after P1b)
    df = flights[COLS].copy()
    n0 = len(df)
    known = df.ORIGIN_AIRPORT.isin(code2tz) & df.DESTINATION_AIRPORT.isin(code2tz)
    df = df[known].reset_index(drop=True)
    info = {"dropped_unmatched_airports": n0 - len(df)}
    print("Rows dropped (unmatched airports):", info["dropped_unmatched_airports"])

    # 2) local scheduled departure -> UTC (wrap-safe: build a datetime,
    #    never subtract HHMM integers)
    h, m = df.SCHEDULED_DEPARTURE // 100, df.SCHEDULED_DEPARTURE % 100
    df["sched_dep_local"] = (
        pd.to_datetime(dict(year=df.YEAR, month=df.MONTH, day=df.DAY))
        + pd.to_timedelta(h * 60 + m, unit="m"))
    df["tz"] = df.ORIGIN_AIRPORT.map(code2tz)

    parts = []
    for tz, g in df.groupby("tz"):
        parts.append(g.sched_dep_local.dt.tz_localize(
            tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC"))
    df["sched_dep_utc"] = pd.concat(parts)
    info["no_utc_dst_clash"] = int(df.sched_dep_utc.isna().sum())
    print("Rows with no UTC time (daylight-saving clash):", info["no_utc_dst_clash"])

    # 3) actual times from the delays, and the label
    df["actual_dep_utc"] = df.sched_dep_utc + pd.to_timedelta(df.DEPARTURE_DELAY, unit="m")
    df["sched_arr_utc"] = df.sched_dep_utc + pd.to_timedelta(df.SCHEDULED_TIME, unit="m")
    df["actual_arr_utc"] = df.sched_arr_utc + pd.to_timedelta(df.ARRIVAL_DELAY, unit="m")
    df["LATE"] = (df.DEPARTURE_DELAY >= 15).astype(int)
    # cancelled rows -> dropped at P6
    # 4) checks
    op = df[(df.CANCELLED == 0) & df.DEPARTURE_DELAY.notna()]
    info["operated"] = len(op)
    info["late_rate"] = float(op.LATE.mean())
    print("Operated flights:", len(op), "| LATE rate:", round(info["late_rate"], 4))
    return df, info


def utc_spot_check(df, per_tz=2, seed=1):
    # A few flights per time zone, local vs UTC, for the report (P3 'done when').
    chk = df.dropna(subset=["sched_dep_utc"]).groupby("tz").sample(per_tz, random_state=seed)
    return chk[["ORIGIN_AIRPORT", "tz", "sched_dep_local", "sched_dep_utc", "DEPARTURE_DELAY"]]
