"""Prediction latency (plan: target below one second per ticket after the model is loaded)."""
import statistics
import time
from pathlib import Path

import pytest

from triageai.inference import TicketClassifier

ROOT = Path(__file__).resolve().parents[1]
MODEL, CONFIG = ROOT / "artifacts" / "final_model.joblib", ROOT / "config" / "routing_config.json"


@pytest.mark.skipif(not (MODEL.exists() and CONFIG.exists()), reason="final model / routing config not built yet")
def test_single_ticket_prediction_is_fast():
    clf = TicketClassifier(MODEL, CONFIG)
    subject, body = "Payment failed", "I tried to purchase the subscription but my payment was declined. " * 5
    clf.predict(subject, body)                                   # warm-up
    times = []
    for _ in range(20):
        t0 = time.perf_counter(); clf.predict(subject, body); times.append(time.perf_counter() - t0)
    assert statistics.median(times) < 1.0, f"median latency {statistics.median(times):.3f}s"


@pytest.mark.skipif(not (MODEL.exists() and CONFIG.exists()), reason="final model / routing config not built yet")
def test_very_long_and_special_character_input_does_not_crash():
    clf = TicketClassifier(MODEL, CONFIG)
    assert clf.predict("Long ticket", "word " * 2000)["routing_status"] in ("AUTO", "REVIEW")       # about 10,000 characters
    assert clf.predict("!!! ### $$$", "<script>alert(1)</script> \u00e9\u00e8 \u4e2d\u6587")["routing_status"] in ("AUTO", "REVIEW")
