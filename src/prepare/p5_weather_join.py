#  P5 - as-of join each flight to the LATEST weather observation at or before T (backward only, 3 h tolerance).
import glob
import os

import pandas as pd

from . import config as C

NUMERIC_WX = [c for c in C.WX_FIELDS if c != "skyc1"]


def load_weather(wx_dir=C.WEATHER_DIR):
    wx = pd.concat([pd.read_csv(f, na_values="M", low_memory=False)
                    for f in sorted(glob.glob(os.path.join(wx_dir, "*.csv")))],
                    ignore_index=True)
    wx["valid"] = pd.to_datetime(wx["valid"], utc=True)
    for c in NUMERIC_WX:
        # trace precip already 0.0001
        wx[c] = pd.to_numeric(wx[c], errors="coerce")
    wx["station"] = wx["station"].astype(str)
    return (wx.drop_duplicates(["station", "valid"])
            .rename(columns={c: "wx_" + c for c in C.WX_FIELDS})
            .sort_values("valid").reset_index(drop=True))


def join_wx(d, wx, tolerance=C.WX_TOLERANCE):
    # Attach wx_* columns and wx_age_min. Rows with no T (the 11 DST-clash rows) are dropped.
    d = d[d["T"].notna()].copy()
    d["ORIGIN_AIRPORT"] = d["ORIGIN_AIRPORT"].astype(str)
    w = wx.copy()
    w["valid"] = w["valid"].astype(d["T"].dtype)            # same time unit as T
    d = d.sort_values("T")
    d = pd.merge_asof(d, w, left_on="T", right_on="valid",
                    left_by="ORIGIN_AIRPORT", right_by="station",
                    direction="backward", tolerance=tolerance)
    d["wx_age_min"] = (d["T"] - d["valid"]).dt.total_seconds() / 60
    assert (d.wx_age_min.dropna() >= 0).all(), "wx_age_min must never be negative"
    return d.reset_index(drop=True)


def missing_weather_by_airport(d, subset):
    # Share of subset flights with no observation within the tolerance, per origin.
    sub = d[d.ORIGIN_AIRPORT.isin(subset)]
    miss = sub.groupby("ORIGIN_AIRPORT")["valid"].apply(lambda s: s.isna().mean())
    print("overall subset share missing:", round(sub["valid"].isna().mean(), 4))
    return miss.sort_values(ascending=False)