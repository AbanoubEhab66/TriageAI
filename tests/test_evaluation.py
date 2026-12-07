import numpy as np
import pandas as pd

from triageai.evaluation import expected_calibration_error, select_candidates, top_k_accuracy


def test_ece_perfect_and_worst():
    assert expected_calibration_error([0.6] * 10, [1] * 6 + [0] * 4) < 1e-9   # 60% confident, 60% right
    assert abs(expected_calibration_error([1.0] * 10, [0] * 10) - 1.0) < 1e-9  # always sure, always wrong
    assert expected_calibration_error([0.0, 0.5], [0, 1]) >= 0                 # confidence 0 is handled


def test_top_k_accuracy():
    classes = ["a", "b", "c"]
    scores = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    assert top_k_accuracy(scores, ["b", "a"], classes, k=2) == 0.5
    assert top_k_accuracy(scores, ["b", "a"], classes, k=3) == 1.0


def test_select_candidates_rule():
    runs = pd.DataFrame({
        "run": ["Dummy__uni", "A__C10", "A__C100", "A__C1000", "B__a1", "B__a2"],
        "family": ["Dummy", "LogReg", "LogReg", "LogReg", "NaiveBayes", "NaiveBayes"],
        "params": ['{}', '{"C": 10}', '{"C": 100}', '{"C": 1000}', '{"alpha": 0.01}', '{"alpha": 0.1}'],
        "cv_macro_f1_mean": [0.05, 0.40, 0.44, 0.445, 0.30, 0.31],
        "cv_macro_f1_std": [0.0, 0.01, 0.01, 0.01, 0.02, 0.02],
        "val_macro_f1": [0.04, 0.4, 0.45, 0.44, 0.3, 0.31],
    })
    out = select_candidates(runs).set_index("family")
    assert out.loc["LogReg", "run"] == "A__C100"        # within 1 std of 0.445 -> smallest C
    assert out.loc["NaiveBayes", "run"] == "B__a2"      # within 1 std -> largest alpha
    assert "Dummy" not in out.index                     # baseline is never a candidate


# ---- Phase 4 metrics -------------------------------------------------------------------------------------
from triageai.evaluation import (brier_score_multiclass, max_calibration_error, per_class_routing, routing_metrics,
                                 select_threshold, wilson_interval)


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3                      # textbook value for 0/10
    lo, hi = wilson_interval(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert np.isnan(wilson_interval(0, 0)[0])


def test_routing_metrics_definitions():
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.3])
    correct = np.array([True, True, False, True, False])
    r = routing_metrics(conf, correct, 0.7)                           # 0.7 itself is AUTO
    assert r["auto_routed"] == 3 and r["auto_errors"] == 1
    assert abs(r["coverage"] - 0.6) < 1e-12 and abs(r["routing_error_rate"] - 1 / 3) < 1e-12
    assert abs(r["coverage"] + r["human_review_rate"] - 1.0) < 1e-12
    assert np.isnan(routing_metrics(conf, correct, 0.99)["routing_error_rate"])   # nothing auto-routed


def test_select_threshold_rule_and_not_achieved_case():
    rng = np.random.default_rng(0)
    conf = np.concatenate([np.full(100, 0.95), np.full(100, 0.5)])
    correct = np.concatenate([np.ones(100, bool), rng.random(100) < 0.2])
    sel = select_threshold(conf, correct, max_error=0.05, min_auto=30)
    assert sel["target_achieved"] and abs(sel["threshold"] - 0.51) < 1e-9     # lowest grid value that excludes the 0.5 group
    assert abs(sel["coverage"] - 0.5) < 1e-9 and sel["routing_error_rate"] == 0.0
    bad = select_threshold(np.full(100, 0.9), np.arange(100) % 2 == 0, max_error=0.05, min_auto=30)
    assert not bad["target_achieved"] and bad["target_max_error"] == 0.05    # target is never changed
    few = select_threshold(conf[:20], correct[:20], max_error=0.05, min_auto=30)
    assert not few["target_achieved"]                                         # not enough auto-routed tickets


def test_mce_brier_and_per_class_routing():
    assert max_calibration_error([1.0, 1.0], [0, 0]) == 1.0
    assert brier_score_multiclass(np.array([[1.0, 0.0], [0.0, 1.0]]), ["a", "b"], ["a", "b"]) == 0.0
    assert abs(brier_score_multiclass(np.array([[0.0, 1.0]]), ["a"], ["a", "b"]) - 2.0) < 1e-12
    tabs = per_class_routing(["a", "a", "b", "b"], ["a", "b", "b", "b"], [0.9, 0.9, 0.9, 0.2], 0.5, ["a", "b"])
    t = tabs["by_true_queue"].set_index("queue")
    assert t.loc["a", "auto_routed"] == 2 and t.loc["a", "auto_errors"] == 1 and t.loc["b", "auto_routed"] == 1
    p = tabs["by_predicted_queue"].set_index("queue")
    assert p.loc["b", "auto_routed"] == 2 and p.loc["b", "auto_errors"] == 1
