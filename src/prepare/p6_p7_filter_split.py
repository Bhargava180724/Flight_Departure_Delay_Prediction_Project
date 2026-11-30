# P6 - row filters and subset.  P7 - split tags and rolling folds.
import numpy as np
import pandas as pd

from . import config as C


def finalize(d, subset):
    # Apply the P6 filters in order. Returns (filtered df, row-count waterfall).
    wf = {"start": len(d)}
    d = d[d.CANCELLED == 0];              wf["not_cancelled"] = len(d)
    d = d[d.DEPARTURE_DELAY.notna()];     wf["has_dep_delay"] = len(d)
    d = d[d.sched_dep_utc.notna()];       wf["has_utc"] = len(d)
    d = d[d.actual_dep_utc > d["T"]];     wf["departed_after_T"] = len(d)
    d = d[d.ORIGIN_AIRPORT.isin(subset)]; wf["in_subset"] = len(d)
    return d.reset_index(drop=True), wf


def add_split(d, test_start=C.TEST_START, gap=C.GAP):
    d["split"] = np.where(d.sched_dep_utc >= test_start, "test",
                        np.where(d.sched_dep_utc >= test_start - gap, "gap", "dev"))
    return d


def fold_table(d, folds=C.FOLDS, gap=C.GAP):
    # Rows per fold: train = dev flights before (validation start - gap).
    dev = d[d.split == "dev"]
    rows = []
    for m, (a, b) in folds.items():
        va = (dev.sched_dep_utc >= a) & (dev.sched_dep_utc < b)
        rows.append({"fold": m, "train_end": str(a - gap), "valid_start": str(a),
                    "valid_end": str(b), "n_train": int((dev.sched_dep_utc < a - gap).sum()),
                    "n_valid": int(va.sum()), "valid_late_rate": float(dev.loc[va, "LATE"].mean())})
    return pd.DataFrame(rows)
