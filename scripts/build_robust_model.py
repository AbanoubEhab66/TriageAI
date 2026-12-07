"""Phase 5: train the robust v2 model on TRAIN only, pick the routing threshold on VALIDATION, compare with v1.

    python scripts/build_robust_model.py            # ~2 minutes on one CPU
The test set is never read. The old model is kept as artifacts/legacy_model_v1.joblib.
"""
import json
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score

from triageai.evaluation import plot_risk_coverage, routing_metrics, select_threshold, top_k_accuracy
from triageai.mlflow_utils import dataset_fingerprint
from triageai.model import load_pipeline, save_pipeline
from triageai.robust import RobustTicketModel, split_sentences
from triageai.routing import load_routing_config, save_routing_config

DATA, ART, CFG, REP = ROOT / "data", ROOT / "artifacts", ROOT / "config" / "routing_config.json", ROOT / "reports" / "phase5_robust"
GRID = np.round(np.arange(0.30, 0.995, 0.005), 3)


def views(df):
    first = [" ".join(filter(None, [str(s) if pd.notna(s) else "", (split_sentences(b) or [""])[0]])) for s, b in zip(df.subject, df.body)]
    return {"full ticket": df[["subject", "body"]],
            "subject + first sentence": pd.DataFrame({"subject": df.subject.fillna(""), "body": [(split_sentences(b) or [""])[0] for b in df.body]}),
            "first sentence only": pd.DataFrame({"subject": "", "body": [(split_sentences(b) or [""])[0] for b in df.body]}),
            "subject only": pd.DataFrame({"subject": df.subject.fillna(""), "body": ""})}


def summarise(model, df, real, y, labels, name):
    rows = []
    for vn, X in views(df).items():
        X = X[(X.subject.str.strip() != "") | (X.body.str.strip() != "")] if vn == "subject only" else X
        keep = X.index
        P = np.asarray(model.predict_proba(X))
        pred = labels[P.argmax(1)]
        yy = y[keep]
        rows.append(dict(model=name, view=vn, tickets=len(keep), accuracy=accuracy_score(yy, pred), macro_f1=f1_score(yy, pred, average="macro"),
                         top2=top_k_accuracy(P, yy, list(labels), 2), top3=top_k_accuracy(P, yy, list(labels), 3),
                         realistic_accuracy=accuracy_score(yy[real[keep]], pred[real[keep]]) if vn == "full ticket" else np.nan,
                         auc_correct=roc_auc_score(pred == yy, P.max(1))))
    return rows


def main():
    t0 = time.time()
    tr, va = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "val.csv")
    tr[["subject", "body"]], va[["subject", "body"]] = tr[["subject", "body"]].fillna(""), va[["subject", "body"]].fillna("")
    sim = pd.read_csv(DATA / "similarity_to_train_val_test.csv").set_index("ticket_id")["max_cosine_to_train"]
    real = (va["ticket_id"].map(sim).to_numpy() < 0.50)
    labels = np.array(json.loads((ART / "label_classes.json").read_text(encoding="utf-8")))
    ytr, yva = tr["queue"].to_numpy(), va["queue"].to_numpy()

    model = RobustTicketModel().fit(tr[["subject", "body"]], ytr, tr["group_id"].to_numpy())
    assert list(model.classes_) == list(labels)
    print(f"trained in {time.time() - t0:.0f}s | out-of-fold accuracy on train {model.oof_accuracy_:.3f}", flush=True)

    # ---- v1 vs v2 on validation, four input styles ------------------------------------------------------------
    legacy_path = ART / "legacy_model_v1.joblib"
    if not legacy_path.exists():
        shutil.copy(ART / "final_model.joblib", legacy_path)
    old = load_pipeline(legacy_path)
    REP.mkdir(parents=True, exist_ok=True)
    comp = pd.DataFrame(summarise(old, va, real, yva, labels, "v1 (before)") + summarise(model, va, real, yva, labels, "v2 (robust)"))
    comp.round(4).to_csv(REP / "v1_vs_v2_validation.csv", index=False)
    print(comp.round(3).to_string(index=False), flush=True)

    # ---- threshold: highest coverage with overall validation routing error <= 5% (same target as addendum v3) -----
    P = np.asarray(model.predict_proba(va[["subject", "body"]]))
    pred, conf = labels[P.argmax(1)], P.max(1)
    ok = pred == yva
    # two conditions: overall validation routing error <= 5% AND realistic-slice routing error <= 10% (the level accepted at 0.65 in v3)
    t_all = pd.DataFrame([routing_metrics(conf, ok, t) for t in GRID]).set_index("threshold")
    t_real = pd.DataFrame([routing_metrics(conf[real], ok[real], t) for t in GRID]).set_index("threshold")
    good = (t_all.auto_routed >= 30) & (t_all.routing_error_rate <= 0.05) & (t_real.auto_routed >= 30) & (t_real.routing_error_rate <= 0.10)
    if good.any():
        sel = dict(threshold=float(good[good].index.min()), target_achieved=True)
    else:
        sel = select_threshold(conf, ok, max_error=0.05, min_auto=30, thresholds=GRID); sel["target_achieved"] = False
    thr = float(sel["threshold"])
    table = pd.DataFrame([routing_metrics(conf, ok, t) for t in GRID])
    table.to_csv(REP / "threshold_table_all.csv", index=False)
    pd.DataFrame([routing_metrics(conf[real], ok[real], t) for t in GRID]).to_csv(REP / "threshold_table_realistic.csv", index=False)
    pd.DataFrame([dict(view=v, **routing_metrics(conf[m], ok[m], thr)) for v, m in (("all", np.ones(len(ok), bool)), ("realistic", real), ("similar_ge_050", ~real))]).to_csv(REP / "routing_at_selected_threshold.csv", index=False)
    p, r, f, s = precision_recall_fscore_support(yva, pred, labels=list(labels), zero_division=0)
    pd.DataFrame(dict(queue=labels, precision=p, recall=r, f1=f, support=s)).round(4).to_csv(REP / "per_class_metrics_validation.csv", index=False)
    try:
        plot_risk_coverage({"v2 (robust), all validation": (conf, ok), "v2 (robust), realistic slice": (conf[real], ok[real])}, REP / "risk_coverage_v2.png", "Risk-coverage, validation", 0.05)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print(f"selected threshold {thr:.3f}: {routing_metrics(conf, ok, thr)}", flush=True)

    # ---- save model + config ----------------------------------------------------------------------------------
    cfg = load_routing_config(CFG)
    split_sha = dataset_fingerprint(DATA / "train.csv", DATA / "val.csv")      # same fingerprint as run_phase4.py
    if cfg.get("split_sha256") not in (None, split_sha):
        raise SystemExit(f"Split fingerprint {split_sha} differs from the config ({cfg['split_sha256']}): the data files changed.")
    save_pipeline(model, ART / "final_model.joblib", metadata=dict(labels=list(labels), model_type="RobustTicketModel v2", trained_on="train only",
                                                                  split_sha256=split_sha, run="RobustTicketModel_v2", calibrated=True))
    cfg["split_sha256"] = split_sha
    cfg.setdefault("legacy_v1", dict(threshold=cfg["threshold"], model_path="artifacts/legacy_model_v1.joblib", validation_metrics=cfg.get("validation_metrics")))
    cfg.update(version=2, threshold=thr, calibration_method="learned_confidence_oof_grouped", model_run="RobustTicketModel_v2",
               selection_rule="docs/phase4_protocol_addendum_v4.md", target_max_routing_error=0.05, target_max_routing_error_realistic=0.10, target_achieved_on_validation_all=bool(sel["target_achieved"]), target_achieved_on_validation_realistic=bool(sel["target_achieved"]),
               created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), test_metrics=None,
               validation_metrics=dict(at_current_threshold=[dict(view=v, **routing_metrics(conf[m], ok[m], thr)) for v, m in (("all", np.ones(len(ok), bool)), ("realistic", real), ("similar_ge_050", ~real))],
                                       accuracy=float(ok.mean()), macro_f1=float(f1_score(yva, pred, average="macro")), top2_accuracy=top_k_accuracy(P, yva, list(labels), 2),
                                       top3_accuracy=top_k_accuracy(P, yva, list(labels), 3), auc_confidence_vs_correct=float(roc_auc_score(ok, conf))))
    hist = cfg.get("threshold_history", [])
    for h in hist:
        if h.get("status") == "current":
            h["status"] = "superseded"
    hist.append(dict(threshold=thr, rule="docs/phase4_protocol_addendum_v4.md", reason="robust model v2 with learned confidence; highest coverage with overall validation routing error <= 5% and realistic-slice routing error <= 10%; test set untouched",
                     date=datetime.now(timezone.utc).strftime("%Y-%m-%d"), status="current"))
    cfg["threshold_history"] = hist
    save_routing_config(cfg, CFG)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
