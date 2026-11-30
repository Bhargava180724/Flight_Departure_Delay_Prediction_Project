"""Model registry: every benchmark model as a Pipeline(preprocessor -> classifier).

    from model.models import build
    pipe = build("lightgbm", seed=0, params={"num_leaves": 63})

All settings (preprocessing kind, default parameters, PCA settings, AdaBoost base tree,
training subsample size) come from configs/modelling.json -> "models". This file only
knows which library class implements each model and how that class names its seed.

`params` (e.g. tuned values) override the config defaults. Plain keys go to the classifier;
keys containing "__" (e.g. "pca__n_components") are passed to the pipeline as they are.
"""
from importlib import import_module

from sklearn.pipeline import Pipeline

from .config import model_cfg, model_names
from .data import categorical
from .preprocess import make_preprocessor

# model name -> (module, class, name of its seed argument or None)
CLASSES = {
    "majority":          ("sklearn.dummy", "DummyClassifier", None),
    "logreg":            ("sklearn.linear_model", "LogisticRegression", None),
    "pca_logreg":        ("sklearn.linear_model", "LogisticRegression", None),
    "decision_tree":     ("sklearn.tree", "DecisionTreeClassifier", "random_state"),
    "random_forest":     ("sklearn.ensemble", "RandomForestClassifier", "random_state"),
    "adaboost":          ("sklearn.ensemble", "AdaBoostClassifier", "random_state"),
    "gradient_boosting": ("sklearn.ensemble", "GradientBoostingClassifier", "random_state"),
    "xgboost":           ("xgboost", "XGBClassifier", "random_state"),
    "lightgbm":          ("lightgbm", "LGBMClassifier", "random_state"),
    "catboost":          ("catboost", "CatBoostClassifier", "random_seed"),
}


def _cls(module, name):
    return getattr(import_module(module), name)


def train_subsample(name):
    """Rows per training fold for this model (None = all rows)."""
    return model_cfg(name).get("train_subsample")


def uses_seed(name):
    """False for models whose result cannot depend on the seed (run once, not once per seed)."""
    return model_cfg(name).get("uses_seed", True)


def build(name, seed=0, params=None, cols=None):
    if name not in CLASSES:
        raise ValueError(f"no class registered for model {name!r}")
    mc = model_cfg(name)
    module, cls_name, seed_arg = CLASSES[name]

    clf_params = dict(mc.get("params", {}))
    if seed_arg:
        clf_params[seed_arg] = seed
    if name == "adaboost":
        tree = _cls("sklearn.tree", "DecisionTreeClassifier")
        clf_params["estimator"] = tree(**mc.get("base_estimator", {}))
    if name == "catboost":
        clf_params["cat_features"] = [c for c in categorical() if cols is None or c in cols]
    clf = _cls(module, cls_name)(**clf_params)

    steps = [("prep", make_preprocessor(mc["prep"], seed, cols))]
    if "pca" in mc:
        pca = _cls("sklearn.decomposition", "PCA")
        steps.append(("pca", pca(**mc["pca"], random_state=seed)))
    steps.append(("clf", clf))
    pipe = Pipeline(steps)

    if params:
        pipe.set_params(**{(k if "__" in k else f"clf__{k}"): v for k, v in params.items()})
    return pipe


MODELS = [m for m in model_names() if m in CLASSES]
