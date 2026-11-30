"""Read configs/modelling.json (all modelling settings).

Path: argument > FDDP_CONFIG environment variable > <repo>/configs/modelling.json.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def config_path(path=None):
    return Path(path or os.environ.get("FDDP_CONFIG") or REPO_ROOT / "configs" / "modelling.json")


@lru_cache(maxsize=None)
def _load(path):
    with open(path) as f:
        return json.load(f)


def cfg(path=None):
    """The whole config as a dict (cached; do not modify it)."""
    return _load(str(config_path(path)))


def model_cfg(name):
    models = cfg()["models"]
    if name not in models:
        raise ValueError(f"unknown model {name!r}; configured models: {list(models)}")
    return models[name]


def model_names():
    return list(cfg()["models"])
