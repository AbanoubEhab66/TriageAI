import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from triageai.calibration import calibrate, fit_temperature, grouped_splits
from triageai.model import build_pipeline


def make_data(n_per_class=40, seed=0):
    rng = np.random.default_rng(seed)
    words = {"Billing": ["invoice", "payment", "refund", "charge"], "Technical": ["error", "crash", "server", "bug"],
             "Sales": ["quote", "pricing", "demo", "plan"]}
    rows, y, groups = [], [], []
    for q, vocab in words.items():
        for i in range(n_per_class):
            body = " ".join(rng.choice(vocab, 6)) + " " + " ".join(rng.choice(["the", "my", "please", "help"], 3))
            rows.append(("ticket " + q.lower(), body)); y.append(q); groups.append(len(groups) // 2)
    return pd.DataFrame(rows, columns=["subject", "body"]), np.array(y), np.array(groups)


def test_grouped_splits_do_not_split_groups():
    X, y, g = make_data()
    splits = grouped_splits(y, g, n_splits=4)
    seen = np.concatenate([te for _, te in splits])
    assert sorted(seen) == list(range(len(y)))                       # a partition of the training set
    for tr, te in splits:
        assert set(g[tr]).isdisjoint(g[te])


def _check_probabilities(est, X, classes):
    p = est.predict_proba(X)
    assert p.shape == (len(X), len(classes))
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert list(est.classes_) == list(classes)                       # class order is the fixed label order


def test_all_calibration_methods_give_valid_probabilities():
    X, y, g = make_data()
    splits = grouped_splits(y, g, n_splits=3)
    classes = sorted(set(y))
    for make in (lambda: LogisticRegression(max_iter=500), lambda: LinearSVC()):
        unfitted = build_pipeline(make(), min_df=1)
        fitted = build_pipeline(make(), min_df=1).fit(X, y)
        for method in ("sigmoid", "isotonic", "temperature"):
            _check_probabilities(calibrate(unfitted, fitted, X, y, splits, method), X, classes)


def test_temperature_is_positive_and_softens_overconfident_scores():
    rng = np.random.default_rng(1)
    y = np.array(["a", "b"] * 100)
    scores = np.where(y[:, None] == np.array(["a", "b"]), 6.0, -6.0) + rng.normal(0, 8, (200, 2))  # very over-confident
    t = fit_temperature(scores, y, ["a", "b"])
    assert t > 1.0
