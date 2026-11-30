"""Preprocessing that is FITTED INSIDE EACH TRAINING FOLD (never on validation or test data).

Every preprocessor is the first step of a sklearn Pipeline, so pipeline.fit(X_train, y_train)
learns medians, scalers, encodings and category lists from the training rows only.
Settings come from configs/modelling.json -> "preprocessing".

kinds
-----
"none"     : passes the features through untouched (majority baseline ignores them).
"linear"   : imputation + missing indicators + scaling; one-hot for low-cardinality
             categoricals; cross-fitted target encoding for the columns listed in
             "target_encode_columns". For logistic regression and the PCA pipeline.
"tree"     : same without scaling, ordinal codes instead of one-hot. For sklearn trees,
             random forest, AdaBoost, GradientBoosting (they need no NaN).
"native"   : no imputation; categoricals become pandas 'category' with the category list
             learned on the training fold. For LightGBM and XGBoost.
"catboost" : no imputation; categoricals as strings. For CatBoost.
"""
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from .config import cfg
from .data import categorical, numeric


def _p():
    return cfg()["preprocessing"]


def _target_encoder(seed):
    """Cross-fitted target encoder with a fixed shuffle (API changed in scikit-learn 1.9)."""
    k = _p()["target_encode_folds"]
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):
        return TargetEncoder(target_type="binary", cv=KFold(k, shuffle=True, random_state=seed))
    return TargetEncoder(target_type="binary", cv=k, random_state=seed)


def make_preprocessor(kind, seed=0, cols=None):
    """cols: optional subset of the features (for the ablation study); default is all of them."""
    p = _p()
    keep = (lambda c: True) if cols is None else (lambda c: c in set(cols))
    cats = [c for c in categorical() if keep(c)]
    nums = [c for c in numeric() if keep(c)]
    high = [c for c in cats if c in p["target_encode_columns"]]
    low = [c for c in cats if c not in high]
    fill_cat = SimpleImputer(strategy="constant", fill_value=p["missing_category"])

    if kind == "none":
        return "passthrough"
    if kind in ("linear", "tree"):
        num_steps = [SimpleImputer(strategy=p["numeric_impute_strategy"],
                                   add_indicator=p["add_missing_indicators"])]
        if kind == "linear":
            num_steps.append(StandardScaler())
            low_enc = make_pipeline(fill_cat, OneHotEncoder(handle_unknown="ignore",
                                                            min_frequency=p["onehot_min_frequency"],
                                                            sparse_output=False))
            high_enc = make_pipeline(SimpleImputer(strategy="constant", fill_value=p["missing_category"]),
                                     _target_encoder(seed), StandardScaler())
        else:
            low_enc = make_pipeline(fill_cat, OrdinalEncoder(handle_unknown="use_encoded_value",
                                                             unknown_value=-1))
            high_enc = make_pipeline(SimpleImputer(strategy="constant", fill_value=p["missing_category"]),
                                     _target_encoder(seed))
        return ColumnTransformer([("num", make_pipeline(*num_steps), nums),
                                  ("cat", low_enc, low),
                                  ("dest", high_enc, high)],
                                 verbose_feature_names_out=False)
    if kind == "native":
        return CategoryDtype(cats)
    if kind == "catboost":
        return CatAsString(cats, p["missing_category"])
    raise ValueError(f"unknown preprocessor kind {kind!r}")


class CategoryDtype(BaseEstimator, TransformerMixin):
    """Categoricals -> pandas 'category' with categories learned on the training fold.
    Values unseen in training become NaN. Numeric columns pass through unchanged."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y=None):
        self.categories_ = {c: pd.Index(pd.unique(X[c].dropna())).sort_values() for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            cats = self.categories_[c]
            X[c] = pd.Categorical(X[c].where(X[c].isin(cats)), categories=cats)   # unseen -> NaN
        return X


class CatAsString(BaseEstimator, TransformerMixin):
    """Categoricals -> str, missing -> a fixed label (CatBoost does its own ordered encoding)."""

    def __init__(self, cols, missing="missing"):
        self.cols = cols
        self.missing = missing

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            X[c] = X[c].fillna(self.missing).astype(str)
        return X


def output_feature_names(fitted_preprocessor, X):
    """Column names after preprocessing (for importances / PCA loadings)."""
    if hasattr(fitted_preprocessor, "get_feature_names_out"):
        try:
            return list(fitted_preprocessor.get_feature_names_out())
        except Exception:
            pass
    return list(X.columns)
