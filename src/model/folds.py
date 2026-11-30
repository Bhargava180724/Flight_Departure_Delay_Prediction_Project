"""Time-only folds on the development data.

Evaluation folds and the gap come from split_manifest.json: validate on each fold's month,
train on every development flight scheduled before (validation start - gap).

The tuning fold comes from configs/modelling.json ("tuning_fold"). It is separate from the
evaluation folds, so hyper-parameters are never chosen on a month that is later reported.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import cfg
from .data import split_manifest


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    valid_idx: np.ndarray
    train_end: pd.Timestamp      # exclusive
    valid_start: pd.Timestamp    # inclusive
    valid_end: pd.Timestamp      # exclusive


def gap(root=None):
    return pd.Timedelta(days=split_manifest(root)["gap_days"])


def evaluation_bounds(root=None):
    return {name: (pd.Timestamp(a), pd.Timestamp(b))
            for name, (a, b) in split_manifest(root)["folds"].items()}


def tuning_bounds():
    t = cfg()["tuning_fold"]
    return t["name"], pd.Timestamp(t["valid_start"]), pd.Timestamp(t["valid_end"])


def _make(d, name, a, b, g):
    t = d["sched_dep_utc"]
    train_end = a - g
    tr = np.flatnonzero((t < train_end).to_numpy())
    va = np.flatnonzero(((t >= a) & (t < b)).to_numpy())
    assert len(tr) and len(va), f"empty fold {name}"
    assert t.iloc[tr].max() < train_end <= a <= t.iloc[va].min(), f"fold {name} is not time-ordered"
    assert (d["split"].iloc[np.r_[tr, va]] == "dev").all(), f"fold {name} contains non-dev rows"
    return Fold(name, tr, va, train_end, a, b)


def rolling_folds(d, root=None, only=None):
    """Yield the evaluation folds (or only those named in `only`)."""
    g = gap(root)
    for name, (a, b) in evaluation_bounds(root).items():
        if only is None or name in only:
            yield _make(d, name, a, b, g)


def tuning_fold(d, root=None):
    name, a, b = tuning_bounds()
    if any(a < vb and va < b for va, vb in evaluation_bounds(root).values()):
        raise ValueError("the tuning fold overlaps an evaluation fold")
    return _make(d, name, a, b, gap(root))


def subsample(idx, n, seed):
    """Random subset of training rows (sorted). n=None keeps all of them."""
    if n is None or n >= len(idx):
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=n, replace=False))
