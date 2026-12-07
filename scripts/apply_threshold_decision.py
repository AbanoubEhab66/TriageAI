"""Apply a documented threshold decision to the frozen model (validation only; the test set is never read).

The model and calibration are NOT touched. The script recomputes the validation routing numbers for the new threshold, writes
reports/phase4_threshold_<NNN>/, and updates config/routing_config.json while keeping the history of earlier decisions.

Usage:
    python scripts/apply_threshold_decision.py --threshold 0.65 --decision-doc docs/phase4_protocol_addendum_v3.md \
        --reason "owner decision: higher coverage, accepted risk documented in the addendum"
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from triageai.data import load_splits
from triageai.evaluation import per_class_routing, routing_metrics, threshold_table
from triageai.model import load_pipeline
from triageai.routing import load_routing_config, save_routing_config

ap = argparse.ArgumentParser()
ap.add_argument("--threshold", type=float, required=True)
ap.add_argument("--decision-doc", required=True)
ap.add_argument("--reason", required=True)
ap.add_argument("--data-dir", default="data"); ap.add_argument("--artifacts-dir", default="artifacts")
ap.add_argument("--config", default="config/routing_config.json")
args = ap.parse_args()
thr = args.threshold
if not 0.0 <= thr <= 1.0:
    raise SystemExit("threshold must be between 0 and 1")
if Path(args.artifacts_dir, "FINAL_TEST_DONE.lock").exists():
    raise SystemExit("The test set was already evaluated: the threshold can no longer be changed.")
if not Path(args.decision_doc).exists():
    raise SystemExit(f"Decision document not found: {args.decision_doc} (write it BEFORE changing the config)")

cfg = load_routing_config(args.config)
_, va, _ = load_splits(args.data_dir)
model, meta = load_pipeline(Path(args.artifacts_dir) / "final_model.joblib", return_metadata=True)
labels = meta["labels"]
sim = pd.read_csv(Path(args.data_dir) / "similarity_to_train_val_test.csv")
sim = sim[sim["split"] == "val"].set_index("ticket_id")["max_cosine_to_train"]
real = va["ticket_id"].map(sim).to_numpy() < 0.50
y = va["queue"].to_numpy()
proba = np.asarray(model.predict_proba(va[["subject", "body"]]))
pred = np.asarray(labels)[proba.argmax(axis=1)]
conf, ok = proba.max(axis=1), pred == y

rep = Path("reports") / f"phase4_threshold_{round(thr * 100):03d}"
rep.mkdir(parents=True, exist_ok=True)
rows = []
for name, m in (("all", np.ones(len(y), bool)), ("realistic", real), ("similar_ge_050", ~real)):
    r = routing_metrics(conf[m], ok[m], thr); r["view"] = name; rows.append(r)
    threshold_table(conf[m], ok[m]).to_csv(rep / f"threshold_table_{name}.csv", index=False)
    tabs = per_class_routing(y[m], pred[m], conf[m], thr, labels)
    tabs["by_true_queue"].round(4).to_csv(rep / f"per_class_routing_by_true_queue_{name}.csv", index=False)
    tabs["by_predicted_queue"].round(4).to_csv(rep / f"per_class_routing_by_predicted_queue_{name}.csv", index=False)
pd.DataFrame(rows).round(4).to_csv(rep / "routing_at_selected_threshold.csv", index=False)

today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
history = cfg.get("threshold_history") or [dict(threshold=cfg["threshold"], rule="docs/phase4_protocol.md (realistic slice, routing error <= 5%, >= 30 auto-routed)",
                                                 status="superseded", date=cfg.get("created_utc", "")[:10])]
old_validation = cfg.get("validation_metrics", {})
cfg["threshold_history"] = history + [dict(threshold=thr, rule=args.decision_doc, reason=args.reason, date=today, status="current")]
cfg["threshold"] = thr
cfg["selection_rule"] = args.decision_doc
all_row = next(r for r in rows if r["view"] == "all"); real_row = next(r for r in rows if r["view"] == "realistic")
cfg["target_achieved_on_validation_all"] = bool(all_row["routing_error_rate"] <= cfg.get("target_max_routing_error", 0.05))
cfg["target_achieved_on_validation_realistic"] = bool(real_row["routing_error_rate"] <= cfg.get("target_max_routing_error", 0.05))
cfg["validation_metrics"] = dict(at_current_threshold=rows,
                                 protocol_v1_selection=old_validation.get("protocol_v1_selection") or old_validation)
cfg["test_metrics"] = None
cfg["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
save_routing_config(cfg, args.config)
print(f"config updated: threshold {thr} | validation all: {all_row['auto_routed']} auto, {all_row['auto_errors']} wrong, "
      f"coverage {all_row['coverage']:.3f}, error {all_row['routing_error_rate']:.3f} ({all_row['error_ci_low']:.3f}-{all_row['error_ci_high']:.3f}) | "
      f"realistic: {real_row['auto_routed']} auto, {real_row['auto_errors']} wrong, error {real_row['routing_error_rate']:.3f}")
