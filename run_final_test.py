"""FINAL evaluation on the test set - run ONCE, after model, calibration and threshold are frozen.

Usage:
    python run_final_test.py --confirm-freeze
The script refuses to run without --confirm-freeze, and refuses to run a second time (lock file).
It does not change the model, the calibration or the threshold. Results are shown as they are, even if the
5% routing-error target is not met.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from triageai.evaluation import (brier_score_multiclass, expected_calibration_error, max_calibration_error,
                                 per_class_routing, plot_confusion, plot_reliability, plot_risk_coverage,
                                 routing_metrics, top_k_accuracy)
from triageai.mlflow_utils import dataset_fingerprint
from triageai.model import load_pipeline
from triageai.routing import load_routing_config, save_routing_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--reports-dir", default="reports/final_test")
    ap.add_argument("--config", default="config/routing_config.json")
    ap.add_argument("--confirm-freeze", action="store_true",
                    help="I confirm model, calibration and threshold are frozen and the team agreed to look at the test set")
    args = ap.parse_args()
    art, data, rep = Path(args.artifacts_dir), Path(args.data_dir), Path(args.reports_dir)
    lock = art / "FINAL_TEST_DONE.lock"
    if not args.confirm_freeze:
        raise SystemExit("Refusing to run: pass --confirm-freeze once model, calibration and threshold are frozen.")
    if lock.exists():
        raise SystemExit(f"Refusing to run: the test set was already evaluated ({lock.read_text().strip()}). "
                         "Running it again would turn the test set into a second validation set.")

    cfg = load_routing_config(args.config)
    model, meta = load_pipeline(art / "final_model.joblib", return_metadata=True)
    labels = meta["labels"]
    if cfg["split_sha256"] != meta["split_sha256"]:
        raise SystemExit("Config and model were built on different splits; refusing to continue.")
    te = pd.read_csv(data / "test.csv")
    sim = pd.read_csv(data / "similarity_to_train_val_test.csv").set_index("ticket_id")["max_cosine_to_train"]
    real = te["ticket_id"].map(sim).to_numpy() < 0.50
    y = te["queue"].to_numpy()
    proba = np.asarray(model.predict_proba(te[["subject", "body"]]))
    assert list(model.classes_) == list(labels)
    pred = np.asarray(labels)[proba.argmax(axis=1)]
    conf, ok = proba.max(axis=1), pred == y
    thr = cfg["threshold"]
    rep.mkdir(parents=True, exist_ok=True)

    result = {}
    for name, m in (("all", np.ones(len(y), bool)), ("realistic", real)):
        r = routing_metrics(conf[m], ok[m], thr)
        r.update(accuracy=float(ok[m].mean()), macro_f1=float(f1_score(y[m], pred[m], average="macro")),
                 ece=expected_calibration_error(conf[m], ok[m]), mce=max_calibration_error(conf[m], ok[m]),
                 brier=brier_score_multiclass(proba[m], y[m], labels), top2_accuracy=top_k_accuracy(proba[m], y[m], labels, 2))
        result[name] = r
        tabs = per_class_routing(y[m], pred[m], conf[m], thr, labels)
        tabs["by_true_queue"].round(4).to_csv(rep / f"per_class_routing_by_true_queue_{name}.csv", index=False)
        tabs["by_predicted_queue"].round(4).to_csv(rep / f"per_class_routing_by_predicted_queue_{name}.csv", index=False)
    pd.DataFrame(result).T.round(4).to_csv(rep / "final_test_summary.csv")
    p, rc, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    pd.DataFrame(dict(queue=labels, precision=p, recall=rc, f1=f, support=s)).round(4).to_csv(rep / "per_class_metrics_test.csv", index=False)
    plot_confusion(y, pred, labels, "Test confusion matrix (final model)", rep / "confusion_matrix_test.png")
    plot_reliability(conf, ok, rep / "reliability_test_all.png", "Test, all tickets")
    plot_reliability(conf[real], ok[real], rep / "reliability_test_realistic.png", "Test, realistic slice")
    plot_risk_coverage({"all tickets": (conf, ok), "realistic slice": (conf[real], ok[real])}, rep / "risk_coverage_test.png", "Test: routing error vs coverage")

    cfg["test_metrics"] = result
    save_routing_config(cfg, args.config)
    lock.write_text(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} threshold={thr} test_sha256={dataset_fingerprint(data / 'test.csv')}\n")
    print(json.dumps({k: {x: round(float(v), 4) for x, v in r.items() if x in ('coverage', 'routing_error_rate', 'error_ci_low', 'error_ci_high', 'auto_routed', 'auto_errors', 'accuracy', 'macro_f1', 'ece')}
                      for k, r in result.items()}, indent=2))


if __name__ == "__main__":
    main()
