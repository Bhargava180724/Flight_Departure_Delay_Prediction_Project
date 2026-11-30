"""Fast tests for the Step 3-7 code: search spaces, feature subsets, final-run guard."""
import os
import subprocess
import sys

import numpy as np
import optuna
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from model.config import cfg  # noqa: E402
from model.data import feature_groups, features, load, Xy  # noqa: E402
from model.models import MODELS, build  # noqa: E402


def test_search_spaces_build_and_apply():
    """Every sampled parameter set must be accepted by models.build (key names like clf__estimator__max_depth)."""
    from tune import suggest
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    spaces = cfg()["tuning"]["search_spaces"]
    assert set(spaces) <= set(MODELS) - {"majority"}
    for name, space in spaces.items():
        params = suggest(optuna.create_study().ask(), space)
        build(name, params=params)      # set_params raises on an unknown parameter name


def test_ablation_conditions_use_every_group_once():
    import run_ablation
    conds = run_ablation.conditions()
    groups = feature_groups()
    assert set(conds["all"]) == set(features())
    for g, cols in groups.items():
        assert set(conds[f"drop_{g}"]) == set(features()) - set(cols)
        assert set(conds[f"only_{g}"]) == set(cols)


@pytest.mark.parametrize("name", ["logreg", "xgboost", "lightgbm"])
def test_models_fit_on_a_feature_subset(name):
    d = load("T30").iloc[:20000]
    X, y = Xy(d)
    cols = feature_groups()["weather"] + ["AIRLINE", "dep_hour"]
    pipe = build(name, params={"n_estimators": 5} if name != "logreg" else {}, cols=cols)
    pipe.fit(X[cols], y)
    assert pipe.predict_proba(X[cols])[:, 1].shape == (len(X),)


def test_final_run_refuses_without_confirm():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run_final.py")], capture_output=True, text=True)
    assert r.returncode != 0 and "--confirm" in (r.stderr + r.stdout)
