import json

import numpy as np

from triageai.routing import AUTO, REVIEW, ConfidenceRouter, load_routing_config, save_routing_config

LABELS = ["Billing", "Technical", "Sales"]


def test_threshold_boundary_is_inclusive():
    r = ConfidenceRouter(0.6, LABELS)
    assert r.route([0.6, 0.3, 0.1])["routing_status"] == AUTO          # confidence == threshold -> AUTO
    assert r.route([0.5999, 0.3, 0.1001])["routing_status"] == REVIEW


def test_output_shape_and_top2():
    out = ConfidenceRouter(0.5, LABELS).route([0.1, 0.7, 0.2])
    assert out["predicted_department"] == "Technical" and out["confidence"] == 0.7
    assert [d["department"] for d in out["top_2"]] == ["Technical", "Sales"]
    assert out["top_2"][0]["score"] == out["confidence"] and out["threshold"] == 0.5


def test_threshold_change_changes_decision():
    p = [0.55, 0.35, 0.10]
    assert ConfidenceRouter(0.5, LABELS).route(p)["routing_status"] == AUTO
    assert ConfidenceRouter(0.6, LABELS).route(p)["routing_status"] == REVIEW


def test_invalid_inputs_are_rejected():
    for bad in (-0.1, 1.2):
        try:
            ConfidenceRouter(bad, LABELS)
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError expected")
    r = ConfidenceRouter(0.5, LABELS)
    for bad in ([0.5, 0.5], [0.5, np.nan, 0.5]):
        try:
            r.route(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError expected")


def test_config_roundtrip_and_validation(tmp_path):
    path = save_routing_config({"threshold": 0.42, "test_metrics": None, "n": np.float64(1.5)}, tmp_path / "c" / "routing_config.json")
    cfg = load_routing_config(path)
    assert cfg["threshold"] == 0.42 and cfg["test_metrics"] is None
    path.write_text(json.dumps({"threshold": 1.5}))
    try:
        load_routing_config(path)
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError expected")
    try:
        load_routing_config(tmp_path / "missing.json")
    except FileNotFoundError as e:
        assert "Routing config not found" in str(e)
    else:
        raise AssertionError("FileNotFoundError expected")
