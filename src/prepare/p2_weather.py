# Source: Iowa Environmental Mesonet, https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py
# Window: 2014-12-30 to 2016-01-02 UTC, routine (report_type 3) + special (4) reports.
# Needs internet. Files already on disk are not downloaded again.

import glob
import os
import time

import pandas as pd

from . import config as C

def download_weather(stations, wx_dir=C.WEATHER_DIR, batch=C.WX_BATCH):
    import requests

    os.makedirs(wx_dir, exist_ok=True)
    for i in range(0, len(stations), batch):
        fn = os.path.join(wx_dir, f"batch_{i // batch}.csv")
        if os.path.exists(fn) and os.path.getsize(fn) > 100000:
            print("already have", fn)
            continue
        group = stations[i:i + batch]
        params = ([("station", s) for s in group] + [("data", f) for f in C.WX_FIELDS]
                + [("sts", C.WX_START), ("ets", C.WX_END), 
                ("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "M"),
                ("report_type", 3), ("report_type", 4)])
        for attempt in range(5):
            r = requests.get(C.WX_URL, params=params, timeout=600)
            if r.status_code == 200 and r.text.startswith("station"):
                break
            print("retry", attempt, "status", r.status_code, r.text[:200])
            time.sleep(30)
        else:
            raise RuntimeError(f"batch {group} failed")
        with open(fn, "w") as f:
            f.write(r.text)
        print(fn, group, len(r.text), "bytes")
        time.sleep(10)

def coverage(stations, wx_dir=C.WEATHER_DIR):
    # Per-station row count, date range, largest gap and missing temperature share.
    w = pd.concat([pd.read_csv(f, na_values="M", low_memory=False)
                for f in sorted(glob.glob(os.path.join(wx_dir, "*.csv")))], 
                ignore_index=True)
    w["valid"] = pd.to_datetime(w["valid"], utc=True)
    cov = w.groupby("station").agg(
        rows=("valid", "size"), first=("valid", "min"), last=("valid", "max"),
        max_gap_h=("valid", lambda s: s.sort_values().diff().max().total_seconds() / 3600),
        tmpf_missing=("tmpf", lambda s: s.isna().mean()))
    print(cov.to_string())
    print("stations with NO weather rows:", [s for s in stations if s not in cov.index])
    return cov
