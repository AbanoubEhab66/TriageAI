"""Probability calibration on the TRAIN split only, with group-aware folds.

Methods compared in Phase 4: sigmoid and isotonic (sklearn CalibratedClassifierCV on the WHOLE pipeline with
pre-computed group-aware splits) and temperature scaling (one parameter, fitted on out-of-fold scores).
Validation and test are never used to fit a calibrator.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict


def grouped_splits(y, groups, n_splits=5, seed=42):
    """Ready-made (train_idx, test_idx) splits that never split a group (StratifiedGroupKFold, shuffled)."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy_X = np.zeros(len(y))
    return list(cv.split(dummy_X, y, groups))


def _scores(estimator, X):
    """Raw scores for temperature scaling: decision values if available, else log-probabilities."""
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X))
    return np.asarray(estimator.predict_log_proba(X))


class TemperatureScaledClassifier(BaseEstimator, ClassifierMixin):
    """Wraps a FITTED estimator: probabilities = softmax(scores / T). Picklable and importable."""

    def __init__(self, estimator, temperature=1.0):
        self.estimator = estimator
        self.temperature = temperature

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict_proba(self, X):
        return softmax(_scores(self.estimator, X) / self.temperature, axis=1)

    def predict(self, X):
        return np.asarray(self.classes_)[self.predict_proba(X).argmax(axis=1)]


def fit_temperature(scores, y, classes):
    """Single T > 0 minimising the negative log-likelihood of softmax(scores / T)."""
    idx = {c: i for i, c in enumerate(classes)}
    yi = np.array([idx[v] for v in y])

    def nll(t):
        return -log_softmax(scores / t, axis=1)[np.arange(len(yi)), yi].mean()

    return float(minimize_scalar(nll, bounds=(0.05, 50.0), method="bounded").x)


def calibrate(unfitted_pipeline, fitted_pipeline, X, y, splits, method):
    """Return a calibrated classifier fitted on (X, y) = TRAIN only.

    sigmoid / isotonic: CalibratedClassifierCV(whole pipeline, cv=splits, ensemble=False):
        the calibrator is fitted on out-of-fold predictions, the base pipeline is refitted on all of train.
    temperature: T fitted on out-of-fold scores; applied to the already fitted pipeline.
    """
    if method in ("sigmoid", "isotonic"):
        return CalibratedClassifierCV(estimator=unfitted_pipeline, cv=splits, method=method, ensemble=False).fit(X, y)
    if method == "temperature":
        probe = "decision_function" if hasattr(unfitted_pipeline, "decision_function") else "predict_log_proba"
        oof = cross_val_predict(unfitted_pipeline, X, y, cv=splits, method=probe)
        t = fit_temperature(np.asarray(oof), y, fitted_pipeline.classes_)
        return TemperatureScaledClassifier(fitted_pipeline, t)
    raise ValueError(f"unknown calibration method: {method}")
