"""Catalogue of propensity models.

Seven architectures, from the simplest to the heaviest. The comparison matters
because the winner depends on how you validate: under a random split they are
all but tied, under a temporal split they separate.

Implementation notes:

- The scikit-learn trees and XGBoost/LightGBM take categoricals natively;
  the linear models and the SVM need one-hot encoding and scaling, so they sit
  inside a Pipeline with their own preprocessing.

- An exact RBF-kernel SVM does not scale to 27,000 rows (cost between
  quadratic and cubic, and `SVC(probability=True)` additionally runs internal
  cross-validation to calibrate). The usual approximation is used instead:
  Nystroem projects into a 500-component space that approximates the RBF
  kernel, with a LinearSVC on top. Since LinearSVC gives no probabilities, it
  is wrapped in CalibratedClassifierCV, which is needed anyway to measure
  log loss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from features import CATEGORICAL, NUMERIC, categorical_mask

SEED = 1234


def _preproc() -> ColumnTransformer:
    """One-hot plus scaling, for the models that cannot digest categoricals."""
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


# --------------------------------------------------------------------------
# Linear models
# --------------------------------------------------------------------------
def make_logistic() -> Pipeline:
    """Baseline: logistic regression without heavy regularisation."""
    return Pipeline([
        ("pre", _preproc()),
        ("clf", LogisticRegression(max_iter=3000, random_state=SEED)),
    ])


def make_elastic_net() -> Pipeline:
    """Elastic net: mixes L1 and L2, useful with many correlated dummies."""
    return Pipeline([
        ("pre", _preproc()),
        # l1_ratio=0.5 sets the L1/L2 mix; from scikit-learn 1.8 it is declared
        # this way, without the deprecated `penalty` argument.
        ("clf", LogisticRegression(
            solver="saga", l1_ratio=0.5, C=0.1,
            max_iter=4000, random_state=SEED,
        )),
    ])


# --------------------------------------------------------------------------
# SVM
# --------------------------------------------------------------------------
def make_svm_rbf() -> Pipeline:
    """SVM with an RBF kernel approximated by Nystroem, then calibrated."""
    return Pipeline([
        ("pre", _preproc()),
        ("rbf", Nystroem(gamma=0.02, n_components=500, random_state=SEED)),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=0.5, dual="auto", max_iter=5000, random_state=SEED),
            method="sigmoid", cv=3,
        )),
    ])


# --------------------------------------------------------------------------
# Tree ensembles
# --------------------------------------------------------------------------
def make_random_forest() -> Pipeline:
    return Pipeline([
        ("pre", _preproc()),
        ("clf", RandomForestClassifier(
            n_estimators=500, min_samples_leaf=20, max_features="sqrt",
            n_jobs=-1, random_state=SEED,
        )),
    ])


def make_hist_gbm() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features=categorical_mask(),
        learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=25,
        random_state=SEED,
    )


def make_xgboost():
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=400, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, min_child_weight=5,
        enable_categorical=True, tree_method="hist",
        eval_metric="logloss", random_state=SEED, n_jobs=-1,
    )


def make_lightgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )


ZOO = {
    "logistic": make_logistic,
    "elastic_net": make_elastic_net,
    "svm_rbf": make_svm_rbf,
    "random_forest": make_random_forest,
    "hist_gbm": make_hist_gbm,
    "xgboost": make_xgboost,
    "lightgbm": make_lightgbm,
}

# Model used by the production pipeline.
#
# Chosen on AUC under TEMPORAL validation, not under a random split. With a
# random split all seven land between 0.796 and 0.804 and the choice would be
# arbitrary; out of time, random_forest and svm_rbf hold at 0.687 while
# lightgbm drops to 0.576 and the linear models to 0.50.
# Between the top two, random_forest wins: same AUC as the SVM, four times
# faster to train, and with interpretable importances, which matters for a
# model that has to be explained to the business.
# Full detail in reports/model_comparison.csv.
DEFAULT = "random_forest"


def build(name: str):
    if name not in ZOO:
        raise KeyError(f"Unknown model: {name}. Options: {list(ZOO)}")
    return ZOO[name]()


def fit_predict(model, X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame):
    """Fit, then return (model, probability of the positive class on test)."""
    model.fit(X_tr, y_tr)
    return model, model.predict_proba(X_te)[:, 1]


def permutation_importance_auc(model, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 5):
    """Permutation importance measured as the drop in AUC.

    Preferred to the tree's built-in importance: it is comparable across
    architectures and expressed in the metric that matters.
    """
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score

    r = permutation_importance(
        model, X, y,
        scoring=lambda est, Xv, yv: roc_auc_score(yv, est.predict_proba(Xv)[:, 1]),
        n_repeats=n_repeats, random_state=SEED,
    )
    return (
        pd.DataFrame({
            "variable": X.columns,
            "auc_drop": r.importances_mean,
            "sd": r.importances_std,
        })
        .sort_values("auc_drop", ascending=False)
        .reset_index(drop=True)
    )
