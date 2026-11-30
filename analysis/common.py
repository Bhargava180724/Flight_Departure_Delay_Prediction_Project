"""Helpers shared by the analysis scripts (Steps 4-6 of the handbook).

All scripts import this first: it puts src/ on the path, reads settings from configs/modelling.json,
and never loads the test period (only run_final.py does).
"""
import json
import os
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model.config import cfg  # noqa: E402
from model.data import Xy, checkpoints, load  # noqa: E402
from model.folds import rolling_folds, subsample  # noqa: E402
from model.metrics import score  # noqa: E402
from model.models import build, train_subsample, uses_seed  # noqa: E402

TUNED = "tuned"


def out_dir(name):
    p = os.path.join(ROOT, "results", name)
    os.makedirs(p, exist_ok=True)
    return p


def cv_results(variant=None, root=None):
    """All cross-validation rows (both checkpoints), optionally for one variant."""
    d = cfg()["output_dir"]
    frames = []
    for c in checkpoints():
        f = os.path.join(root or ROOT, d, f"cv_{c}.csv")
        if os.path.exists(f):
            frames.append(pd.read_csv(f, dtype={"fold": str}))
    r = pd.concat(frames, ignore_index=True)
    if "variant" not in r.columns:
        r["variant"] = "default"
    r["variant"] = r["variant"].fillna("default")
    return r if variant is None else r[r.variant == variant]


def tuned_params(ckpt):
    """Tuned parameters {model: {param: value}} for a checkpoint (written by tune.py)."""
    path = os.path.join(ROOT, cfg()["tuning"]["best_params_pattern"].format(checkpoint=ckpt))
    return json.load(open(path)) if os.path.exists(path) else {}


def ranked_models(ckpt, variant=TUNED, exclude=("majority",)):
    """Models ordered by mean ROC-AUC for this checkpoint (tuned runs, falling back to default)."""
    r = cv_results()
    sub = r[(r.checkpoint == ckpt) & (r.variant == variant)]
    if sub.empty:
        sub = r[(r.checkpoint == ckpt) & (r.variant == "default")]
    m = sub.groupby("model").roc_auc.mean().sort_values(ascending=False)
    return [k for k in m.index if k not in exclude]


def fit_predict(name, X, y, fold, params, seed=0, cols=None, n_train=None):
    """Fit one model on a fold's training rows and return validation probabilities and fit seconds."""
    tr = subsample(fold.train_idx, n_train if n_train is not None else train_subsample(name), seed)
    pipe = build(name, seed=seed, params=params, cols=cols)
    Xc = X if cols is None else X[list(cols)]
    t0 = time.time()
    pipe.fit(Xc.iloc[tr], y[tr])
    fit_s = time.time() - t0
    return pipe, pipe.predict_proba(Xc.iloc[fold.valid_idx])[:, 1], fit_s


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", os.path.relpath(path, ROOT))


def ece(y, p, bins=10):
    """Expected calibration error with equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def reliability(y, p, bins=10):
    """Mean predicted probability and observed LATE rate per equal-frequency bin."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return (np.array([p[idx == b].mean() for b in range(bins)]), np.array([y[idx == b].mean() for b in range(bins)]))
