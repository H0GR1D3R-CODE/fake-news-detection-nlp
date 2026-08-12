"""
Steps 6 and 7 of the proposed methodology - Model Training and Classification.

The three algorithms named in the proposal are all here:

  Logistic Regression      trained on the full sparse feature union
  Support Vector Machine   LinearSVC, calibrated so it can report probabilities
  Random Forest            trained on the compact dense view (LSA + stylometry)

A soft-voting ensemble of the three is added on top. It costs nothing extra to
train and gives the web app a fourth opinion to display.
"""

from __future__ import annotations

import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from . import config


class NewsClassifier:
    """Thin wrapper so all three models expose the same interface.

    The awkward bit this hides: Random Forest sees a different (dense) matrix
    from the linear models, so callers would otherwise have to remember which
    matrix goes with which estimator.
    """

    def __init__(self, name: str, estimator, uses_dense: bool = False):
        self.name = name
        self.label = config.MODEL_LABELS.get(name, name)
        self.estimator = estimator
        self.uses_dense = uses_dense
        self.train_seconds = 0.0

    def fit(self, X_sparse, X_dense, y):
        X = X_dense if self.uses_dense else X_sparse
        start = time.perf_counter()
        self.estimator.fit(X, y)
        self.train_seconds = round(time.perf_counter() - start, 2)
        return self

    def predict(self, X_sparse, X_dense):
        return self.estimator.predict(X_dense if self.uses_dense else X_sparse)

    def predict_proba(self, X_sparse, X_dense):
        X = X_dense if self.uses_dense else X_sparse
        return self.estimator.predict_proba(X)[:, 1]

    @property
    def coefficients(self):
        """Feature weights, if this is a linear model. None otherwise."""
        est = self.estimator
        if hasattr(est, "coef_"):
            return np.ravel(est.coef_)
        # CalibratedClassifierCV hides the real estimator one level down.
        if hasattr(est, "calibrated_classifiers_"):
            inner = est.calibrated_classifiers_[0].estimator
            if hasattr(inner, "coef_"):
                return np.ravel(inner.coef_)
        return None


def build_models() -> list[NewsClassifier]:
    """The three algorithms from the proposal, in the order it lists them."""
    logreg = LogisticRegression(
        random_state=config.RANDOM_STATE, **config.LOGREG_PARAMS
    )

    # LinearSVC has no predict_proba. Wrapping it in CalibratedClassifierCV
    # (Platt scaling) gives us calibrated probabilities, which the confidence
    # gauge in the UI and the soft-voting ensemble both need.
    svm = CalibratedClassifierCV(
        LinearSVC(random_state=config.RANDOM_STATE, **config.SVM_PARAMS),
        method="sigmoid",
        cv=3,
    )

    forest = RandomForestClassifier(**config.RF_PARAMS)

    return [
        NewsClassifier("logistic_regression", logreg),
        NewsClassifier("linear_svm", svm),
        NewsClassifier("random_forest", forest, uses_dense=True),
    ]


class VotingEnsemble:
    """Averages the probabilities of the fitted models.

    Written by hand rather than using sklearn's VotingClassifier because the
    members do not all consume the same feature matrix.
    """

    name = "ensemble"
    label = config.MODEL_LABELS["ensemble"]
    uses_dense = False
    train_seconds = 0.0

    def __init__(self, members: list[NewsClassifier], weights=None):
        self.members = members
        self.weights = np.asarray(weights if weights else [1.0] * len(members))
        self.weights = self.weights / self.weights.sum()

    def predict_proba(self, X_sparse, X_dense):
        stacked = np.vstack(
            [m.predict_proba(X_sparse, X_dense) for m in self.members]
        )
        return np.average(stacked, axis=0, weights=self.weights)

    def predict(self, X_sparse, X_dense):
        return (self.predict_proba(X_sparse, X_dense) >= 0.5).astype(int)

    @property
    def coefficients(self):
        return None


def save_models(models, feature_builder) -> None:
    joblib.dump(feature_builder, config.VECTORISER_FILE, compress=3)
    for model in models:
        if isinstance(model, NewsClassifier):
            joblib.dump(
                model.estimator,
                config.MODEL_DIR / f"{model.name}.joblib",
                compress=3,
            )
    print(f"  models written to {config.MODEL_DIR}")


def load_models():
    """Rebuild the trained stack from disk. Used by the Flask app."""
    if not config.VECTORISER_FILE.exists():
        raise FileNotFoundError(
            "No trained model found. Run `python train.py` first."
        )

    builder = joblib.load(config.VECTORISER_FILE)

    models = []
    for name in ("logistic_regression", "linear_svm", "random_forest"):
        path = config.MODEL_DIR / f"{name}.joblib"
        if not path.exists():
            continue
        estimator = joblib.load(path)
        models.append(
            NewsClassifier(name, estimator, uses_dense=(name == "random_forest"))
        )

    if not models:
        raise FileNotFoundError("Feature pipeline found but no model files.")

    return builder, models
