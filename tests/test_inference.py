import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from triageai.inference import TicketClassifier
from triageai.model import build_pipeline, save_pipeline
from triageai.routing import save_routing_config

CONTRACT = {"predicted_department", "confidence", "routing_status", "top_2", "top_3", "mode", "threshold"}


def _artifacts(tmp_path, threshold=0.5):
    X = pd.DataFrame({"subject": ["invoice wrong", "server crash", "pricing quote", "refund please", "bug error", "demo plan"] * 5,
                      "body": ["billing payment charge", "error outage down", "quote plan price", "billing refund", "crash error", "demo pricing"] * 5})
    y = ["Billing", "Technical", "Sales", "Billing", "Technical", "Sales"] * 5
    pipe = build_pipeline(LogisticRegression(max_iter=500), min_df=1).fit(X, y)
    save_pipeline(pipe, tmp_path / "model.joblib", metadata=dict(labels=list(pipe.classes_)))
    save_routing_config({"threshold": threshold}, tmp_path / "routing_config.json")
    return tmp_path / "model.joblib", tmp_path / "routing_config.json"


def test_predict_returns_the_app_contract(tmp_path):
    model, cfg = _artifacts(tmp_path)
    out = TicketClassifier(model, cfg).predict("server crash", "error outage")
    assert set(out) == CONTRACT and out["mode"] == "MODEL"
    assert out["routing_status"] in ("AUTO", "REVIEW") and len(out["top_2"]) == 2
    assert out["top_2"][0]["department"] == out["predicted_department"]


def test_subject_only_body_only_and_empty(tmp_path):
    model, cfg = _artifacts(tmp_path)
    clf = TicketClassifier(model, cfg)
    clf.predict("server crash", "")                 # accepted
    clf.predict("", "billing refund please")        # accepted
    for subject, body in (("", ""), ("   ", None)):
        try:
            clf.predict(subject, body)
        except ValueError as e:
            assert "Empty ticket" in str(e)
        else:
            raise AssertionError("ValueError expected")


def test_changing_threshold_changes_status(tmp_path):
    model, cfg = _artifacts(tmp_path)
    low = TicketClassifier(model, cfg, threshold=0.0).predict("server crash", "error")
    high = TicketClassifier(model, cfg, threshold=1.0).predict("server crash", "error")
    assert low["routing_status"] == "AUTO" and high["routing_status"] == "REVIEW"


def test_missing_files_give_clear_errors(tmp_path):
    model, cfg = _artifacts(tmp_path)
    for args, msg in (((tmp_path / "nope.joblib", cfg), "Model file not found"), ((model, tmp_path / "nope.json"), "Routing config not found")):
        try:
            TicketClassifier(*args)
        except FileNotFoundError as e:
            assert msg in str(e)
        else:
            raise AssertionError("FileNotFoundError expected")


def test_label_order_mismatch_is_detected(tmp_path):
    model, cfg = _artifacts(tmp_path)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(["Technical", "Billing", "Sales"]))     # wrong order
    try:
        TicketClassifier(model, cfg, labels_path=labels)
    except ValueError as e:
        assert "Label order" in str(e)
    else:
        raise AssertionError("ValueError expected")
