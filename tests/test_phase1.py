"""Sanity and leakage tests for the modelling foundation.   Run:  python -m pytest -q

Expected values are read from the frozen manifests and the config, not typed in.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model.config import cfg                                                 # noqa: E402
from model.data import (Xy, checkpoints, data_dir, feature_groups, features,  # noqa: E402
                        label, load, non_inputs, split_manifest)
from model.folds import evaluation_bounds, gap, rolling_folds, subsample, tuning_fold  # noqa: E402
from model.metrics import score                                              # noqa: E402
from model.models import MODELS, build, uses_seed                            # noqa: E402

FIRST = checkpoints()[0] if (data_dir() / "feature_spec.json").exists() else None
pytestmark = pytest.mark.skipif(FIRST is None or not (data_dir() / f"features_{FIRST}.parquet").exists(),
                                reason="frozen files not found (set FDDP_DATA)")


@pytest.fixture(scope="module")
def dev():
    return load(FIRST)


def test_dev_only(dev):
    assert set(dev.split.unique()) == {"dev"}
    test_start = pd.Timestamp(split_manifest()["test_start"])
    assert dev.sched_dep_utc.max() < test_start - gap()


def test_final_has_test_but_no_gap():
    d = load(checkpoints()[-1], final=True, verify=False)
    assert set(d.split.unique()) == {"dev", "test"}
    assert (d.split == "test").sum() == split_manifest()["test_flights"][checkpoints()[-1]]


def test_feature_groups_cover_whitelist():
    feature_groups()                               # asserts full, non-overlapping coverage


def test_whitelist_has_no_non_inputs():
    assert not set(features()) & non_inputs()


def test_Xy_rejects_non_inputs(dev):
    with pytest.raises(AssertionError):
        Xy(dev, cols=features() + [label()])


def test_folds_are_forward_chaining(dev):
    folds = list(rolling_folds(dev)) + [tuning_fold(dev)]
    assert [f.name for f in folds] == list(evaluation_bounds()) + [cfg()["tuning_fold"]["name"]]
    t = dev.sched_dep_utc
    for f in folds:
        assert not np.intersect1d(f.train_idx, f.valid_idx).size
        assert t.iloc[f.train_idx].max() < f.valid_start - gap()
        assert t.iloc[f.valid_idx].min() >= f.valid_start and t.iloc[f.valid_idx].max() < f.valid_end


def test_subsample_is_reproducible():
    idx = np.arange(1000)
    assert np.array_equal(subsample(idx, 100, 3), subsample(idx, 100, 3))
    assert subsample(idx, None, 0) is idx


def test_every_configured_model_builds():
    for name in MODELS:
        build(name, seed=0)


def test_preprocessing_learns_from_training_rows_only(dev):
    """A category never seen in training must be treated as unknown in validation."""
    f = next(rolling_folds(dev))
    X, y = Xy(dev)
    tr = subsample(f.train_idx, 50_000, 0)
    Xtr, Xva = X.iloc[tr].copy(), X.iloc[f.valid_idx[:5000]].copy()
    col = cfg()["preprocessing"]["target_encode_columns"][0]
    unseen = "__unseen__"
    assert unseen not in set(Xtr[col])
    Xva[col] = unseen
    for name in ["logreg", "decision_tree"]:
        p = build(name).fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
        assert np.isfinite(p).all()
    prep = build("lightgbm").named_steps["prep"].fit(Xtr)
    assert unseen not in prep.categories_[col]
    assert prep.transform(Xva)[col].isna().all()


def test_variants_keep_runs_apart(tmp_path):
    """Runs with other params or subsample sizes must never skip, replace or average with default runs."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_cv import DEFAULT_VARIANT, read_results, variant_name
    from model.metrics import summarize

    assert variant_name() == DEFAULT_VARIANT
    assert variant_name("configs/best_params.json") == "best_params"
    assert variant_name(None, 200000) == f"{DEFAULT_VARIANT}_sub200000"
    assert len({variant_name(), variant_name(None, 200000), variant_name("x/best_params.json")}) == 3

    old = tmp_path / "old.csv"                     # file written before the variant column existed
    pd.DataFrame({"checkpoint": ["T"], "model": ["m"], "fold": ["7"], "seed": [0],
                  "roc_auc": [0.8], "pr_auc": [0.6], "pr_lift": [3.0], "brier": [0.1]}).to_csv(old, index=False)
    r = read_results(old)
    assert list(r.variant) == [DEFAULT_VARIANT]

    r2 = pd.concat([r, r.assign(variant="best_params", roc_auc=0.9)], ignore_index=True)
    s = summarize(r2)
    assert len(s) == 2 and set(s.variant) == {DEFAULT_VARIANT, "best_params"}


def test_majority_baseline(dev):
    assert not uses_seed("majority")
    f = list(rolling_folds(dev))[-1]
    X, y = Xy(dev)
    p = build("majority").fit(X.iloc[f.train_idx], y[f.train_idx]).predict_proba(X.iloc[f.valid_idx])[:, 1]
    m = score(y[f.valid_idx], p)
    assert m["roc_auc"] == 0.5
    assert abs(m["pr_auc"] - m["base_rate"]) < 1e-9
