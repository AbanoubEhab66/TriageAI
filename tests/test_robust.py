"""Robust v2 model: text helpers, probability vector, confidence/ranking split, and the saved model."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from triageai.robust import RobustTicketModel, _spread, augmented_texts, split_sentences, strip_boilerplate, view_text

ROOT = Path(__file__).resolve().parents[1]
MODEL, CONFIG = ROOT / "artifacts" / "final_model.joblib", ROOT / "config" / "routing_config.json"


def test_boilerplate_is_removed_but_content_is_kept():
    body = "Dear Customer Support Team,\n\nMy invoice is wrong. Please fix it.\n\nBest regards,\nAna"
    assert strip_boilerplate(body) == "My invoice is wrong. Please fix it."
    assert split_sentences(body) == ["My invoice is wrong.", "Please fix it."]
    assert view_text("Invoice", body) == "invoice my invoice is wrong. please fix it."


def test_augmentation_keeps_labels_and_adds_short_variants():
    X, y = augmented_texts(["Invoice wrong"], ["Dear team, my invoice is wrong. Please fix it. Thanks."], ["Billing"], n_rand=2)
    assert set(y) == {"Billing"} and len(X) == len(y) >= 5
    assert "invoice wrong" in X and any(len(t.split()) <= 5 for t in X)
    assert augmented_texts([""], [""], ["Billing"])[0] == [""]            # an empty ticket does not crash


def test_spread_keeps_the_top_class_on_top_and_sums_to_one():
    rng = np.random.default_rng(0)
    for conf in (0.0, 0.05, 0.3, 0.7, 1.0):
        w = rng.random(9); w /= w.sum()
        c, rest = _spread(conf, w)
        assert abs(c + rest.sum() - 1) < 1e-9 and rest.max() < c


def _toy():
    X = pd.DataFrame({"subject": ["invoice wrong", "server crash", "pricing quote", "refund please", "bug error", "demo plan"] * 20,
                      "body": ["billing payment charge", "error outage down", "quote plan price", "billing refund", "crash error", "demo pricing"] * 20})
    y = np.array(["Billing", "Technical", "Sales", "Billing", "Technical", "Sales"] * 20)
    return X, y, np.arange(len(y)) // 2


def test_toy_model_probabilities_and_scores_are_consistent():
    X, y, groups = _toy()
    m = RobustTicketModel(n_splits=3, k=3).fit(X, y, groups)
    P = m.predict_proba(X.head(12))
    assert np.allclose(P.sum(1), 1) and (P >= 0).all()
    ranking, conf = m.predict_scores(X.head(12))
    assert np.allclose(ranking.sum(1), 1) and ((conf > 0) & (conf < 1)).all()
    assert (ranking.argmax(1) == P.argmax(1)).all()


@pytest.mark.skipif(not (MODEL.exists() and CONFIG.exists()), reason="final model / routing config not built yet")
def test_saved_model_handles_short_typed_tickets():
    from triageai.inference import TicketClassifier
    clf = TicketClassifier(MODEL, CONFIG, labels_path=ROOT / "artifacts" / "label_classes.json")
    out = clf.predict("Invoice wrong", "I was charged twice on my credit card this month")
    assert out["predicted_department"] == "Billing and Payments" and out["routing_status"] == "AUTO"
    assert len(out["top_3"]) == 3 and out["top_3"][0]["department"] == out["predicted_department"]
    out = clf.predict("", "The service is unavailable because of scheduled maintenance")
    assert out["predicted_department"] == "Service Outages and Maintenance"
