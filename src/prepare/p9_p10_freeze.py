# P9 - column audit.  P10 - write the frozen files, checksums and manifests, lock them.
import hashlib
import json
import os
import stat
import sys

import numpy as np
import pandas as pd
import sklearn

from . import config as C

OUTCOLS = C.FEATURES + C.KEEP_EXTRA

AUDIT = {
    "dep_hour": ("known-in-advance", "Hour of scheduled local departure"),
    "dow": ("known-in-advance", "Day of week of scheduled departure"),
    "MONTH": ("known-in-advance", "Calendar month from the schedule"),
    "AIRLINE": ("static", "Carrier identity"),
    "ORIGIN_AIRPORT": ("static", "Route origin"),
    "DESTINATION_AIRPORT": ("static", "Route destination"),
    "DISTANCE": ("static", "Route property"),
    "SCHEDULED_TIME": ("known-in-advance", "Published scheduled block time"),
    "origin_sched_deps_hr": ("known-in-advance", "Scheduled departures at origin in that UTC hour (published schedule, incl. later-cancelled)"),
    "turn_slack_min": ("known-in-advance", "Scheduled arrival of previous leg to this scheduled departure"),
    "prev_landed_by_T": ("observed-by-T", "1 if the aircraft's previous leg had landed at or before T"),
    "prev_arr_delay_T": ("observed-by-T", "Previous leg arrival delay, only if landed at or before T, else missing"),
    "origin_dep_cnt_120": ("observed-by-T", "Departures from origin in the 120 min up to T"),
    "origin_late_rate_120": ("observed-by-T", "Share of those departures that were >=15 min late"),
    "origin_mean_delay_120": ("observed-by-T", "Mean departure delay of those departures"),
    "wx_age_min": ("observed-by-T", "Age of the weather observation at T"),
    "LATE": ("label", "DEPARTURE_DELAY >= 15; target, never an input"),
    "split": ("bookkeeping", "dev / gap / test tag from sched_dep_utc"),
    "sched_dep_utc": ("bookkeeping", "Scheduled departure in UTC; used for splits"),
    "T": ("bookkeeping", "Checkpoint time = scheduled departure minus lead"),
    "TAIL_NUMBER": ("bookkeeping", "Key only, never an input"),
    "DEPARTURE_DELAY": ("outcome-like", "Post-hoc analysis only, never an input"),
    "DIVERTED": ("outcome-like", "Post-hoc analysis only, never an input"),
}
for _c in ["AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]:
    AUDIT[_c] = ("outcome-like", "Delay cause, known only afterwards; post-hoc analysis only, never an input")
for _c in C.WX_FIELDS:
    AUDIT["wx_" + _c] = ("observed-by-T", f"Latest IEM ASOS/METAR '{_c}' at or before T (<=3h old)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_audit(out_dir):
    audit = pd.DataFrame([(c, *AUDIT[c], "input" if c in C.FEATURES else "not an input")
                        for c in OUTCOLS],
                        columns=["column", "type", "justification", "role"])
    assert len(audit) == len(OUTCOLS)
    audit.to_csv(os.path.join(out_dir, "column_audit.csv"), index=False)


def freeze(d30, d360, wf30, wf360, subset, cancelled_with_dep_time, out_dir=C.OUT_DIR,
            wx_download_date="2026-11-26", lock=True):
    os.makedirs(out_dir, exist_ok=True)
    write_audit(out_dir)

    # frozen feature files
    files, nrows = [], {}
    for tag, d in [("T30", d30), ("T360", d360)]:
        p = os.path.join(out_dir, f"features_{tag}.parquet")
        out = d[OUTCOLS].sort_values("sched_dep_utc").reset_index(drop=True)
        out.to_parquet(p, index=False)
        nrows[f"features_{tag}.parquet"] = len(out)
        files.append(p)
        print(p, out.shape)

    with open(os.path.join(out_dir, "feature_spec.json"), "w") as f:
        json.dump({"features": C.FEATURES, "categorical": C.CATEGORICAL, "label": "LATE",
                "checkpoints_min": C.CHECKPOINTS,
                "dtypes": {c: str(d30[c].dtype) for c in C.FEATURES}}, f, indent=2)

    split_manifest = {
        "test_start": str(C.TEST_START), "gap_days": 1,
        "test_flights": {"T30": int((d30.split == "test").sum()),
                        "T360": int((d360.split == "test").sum())},
        "counts_T30": d30.split.value_counts().to_dict(),
        "counts_T360": d360.split.value_counts().to_dict(),
        "folds": {str(m): [str(a), str(b)] for m, (a, b) in C.FOLDS.items()},
    }
    with open(os.path.join(out_dir, "split_manifest.json"), "w") as f:
        json.dump(split_manifest, f, indent=2, default=str)

    files += [os.path.join(out_dir, n) for n in ["feature_spec.json", "split_manifest.json", "column_audit.csv"]]
    data_manifest = {
        "created": str(pd.Timestamp.now(tz="UTC")),
        "sources": {"flights": "US DOT/BTS On-Time Performance 2015, via Kaggle aakashattuluri/ml-fddp-data",
                    "weather": f"Iowa Environmental Mesonet ASOS/METAR archive, downloaded {wx_download_date}"},
        "rows": nrows,
        "waterfall": {"T30": wf30, "T360": wf360},
        "notes": {"october_numeric_airport_ids": "mapped to IATA by matching Sep/Nov flights; 2473 rows unmapped and dropped",
                "cancelled_with_departure_time": cancelled_with_dep_time,
                "subset": subset},
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__,
                    "numpy": np.__version__, "sklearn": sklearn.__version__},
        "sha256": {os.path.basename(p): sha256(p) for p in files},
    }
    manifest_path = os.path.join(out_dir, "data_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(data_manifest, f, indent=2, default=str)
    files.append(manifest_path)

    # ---- verify by reloading, then lock ------------------------------------------------
    for p in files[:2]:
        back = pd.read_parquet(p)
        assert len(back) == nrows[os.path.basename(p)]
        assert set(back.columns) == set(OUTCOLS)
        assert not set(C.FORBIDDEN) & set(back.columns[:len(C.FEATURES)])
    for p in files[:-1]:
        assert sha256(p) == data_manifest["sha256"][os.path.basename(p)]
    if lock:
        for p in files:
            os.chmod(p, stat.S_IREAD)
    print("test:", split_manifest["test_start"], split_manifest["test_flights"])
    print("FROZEN. Files:", [os.path.basename(p) for p in files])
    return data_manifest