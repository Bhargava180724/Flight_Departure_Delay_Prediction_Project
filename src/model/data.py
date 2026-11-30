"""Load the frozen feature files.

    from model.data import load, Xy
    d = load("T30")            # development rows only (split == "dev")
    X, y = Xy(d)

Nothing about the data is hard-coded here: the feature list, categoricals and checkpoints
come from feature_spec.json, the columns that must never be inputs from column_audit.csv,
and the file hashes from data_manifest.json.

The test period is only returned by load(..., final=True), which is meant to be called
once, by the final evaluation script. The gap rows are never returned.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT, cfg


def data_dir(root=None):
    """Folder with the frozen files: argument > FDDP_DATA env variable > repo root."""
    return Path(root or os.environ.get("FDDP_DATA") or REPO_ROOT)


@lru_cache(maxsize=None)
def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _json(name, root=None):
    return _read_json(str(data_dir(root) / name))


def spec(root=None):
    return _json("feature_spec.json", root)


def split_manifest(root=None):
    return _json("split_manifest.json", root)


def checkpoints(root=None):
    """Checkpoint names, e.g. ['T30', 'T360'], from feature_spec.json."""
    return list(spec(root)["checkpoints_min"])


def features(root=None):
    return list(spec(root)["features"])


def categorical(root=None):
    return list(spec(root)["categorical"])


def numeric(root=None):
    cats = set(categorical(root))
    return [f for f in features(root) if f not in cats]


def label(root=None):
    return spec(root)["label"]


def non_inputs(root=None):
    """Columns the column audit marks as 'not an input' (label, bookkeeping, outcome-like)."""
    audit = pd.read_csv(data_dir(root) / "column_audit.csv")
    return set(audit.loc[audit.role != "input", "column"])


def feature_groups(root=None):
    """Feature groups for the ablation study (from configs/modelling.json), checked against the spec."""
    groups = cfg()["feature_groups"]
    grouped = [c for cols in groups.values() for c in cols]
    assert sorted(grouped) == sorted(features(root)), "feature_groups must cover every feature exactly once"
    return groups


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(checkpoint, final=False, verify=True, extra_cols=(), root=None):
    """Return one row per flight: whitelisted features, label, split and sched_dep_utc.

    final=False (default): development rows only. Use this for everything except the
                           single final test run.
    final=True           : development + test rows (gap rows still excluded).
    extra_cols           : post-hoc columns for analysis (e.g. "LATE_AIRCRAFT_DELAY").
                           They are returned but never used by Xy().
    """
    if checkpoint not in checkpoints(root):
        raise ValueError(f"checkpoint must be one of {checkpoints(root)}")
    name = f"features_{checkpoint}.parquet"
    path = data_dir(root) / name
    if verify:
        expected = _json("data_manifest.json", root)["sha256"][name]
        if _sha256(path) != expected:
            raise RuntimeError(f"{name} does not match data_manifest.json - the frozen data changed")

    y_col = label(root)
    cols = list(dict.fromkeys(features(root) + [y_col, "split", "sched_dep_utc", *extra_cols]))
    d = pd.read_parquet(path, columns=cols)

    keep = ["dev", "test"] if final else ["dev"]
    d = d[d.split.isin(keep)].reset_index(drop=True)
    if not final:
        assert (d.split == "dev").all(), "test or gap rows leaked into development data"

    # categoricals as plain object columns with np.nan for missing (sklearn-friendly)
    for c in categorical(root):
        s = d[c].astype(object)
        d[c] = s.where(s.notna(), np.nan)
    return d


def Xy(d, cols=None, root=None):
    """Feature matrix (whitelisted columns only) and label vector."""
    cols = list(cols or features(root))
    bad = set(cols) - set(features(root))
    assert not bad, f"not in the feature whitelist: {sorted(bad)}"
    assert not set(cols) & non_inputs(root), "a non-input column was requested"
    return d[cols], d[label(root)].to_numpy()
