"""Phase 4 - calibration, threshold selection, routing evaluation on VALIDATION (the test set is never read).

Usage:
    python run_phase4.py --data-dir data --artifacts-dir artifacts --reports-dir reports/phase4 \
                         --config config/routing_config.json [--quick]
Follows docs/phase4_protocol.md exactly.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from triageai.calibration import calibrate, grouped_splits
from triageai.data import compute_strict_groups, get_labels, load_splits
from triageai.evaluation import (brier_score_multiclass, expected_calibration_error, max_calibration_error,
                                 per_class_routing, plot_reliability, plot_risk_coverage, routing_metrics,
                                 select_threshold, threshold_table, top_k_accuracy)
from triageai.mlflow_utils import dataset_fingerprint
from triageai.model import FEATURES, build_pipeline, load_pipeline, make_classifier, save_pipeline
from triageai.routing import save_routing_config

METHODS = ["raw", "sigmoid", "isotonic", "temperature"]
TIE_COVERAGE = 0.02


def metrics_for(proba, pred, y, classes, real_mask):
    """Calibration + routing metrics on two views: all validation tickets and the realistic slice."""
    out = {}
    for view, m in (("all", np.ones(len(y), bool)), ("real", real_mask)):
        conf, ok, yy = proba[m].max(axis=1), (pred[m] == y[m]), y[m]
        sel = select_threshold(conf, ok)
        out.update({
            f"{view}_tickets": int(m.sum()), f"{view}_accuracy": float(ok.mean()),
            f"{view}_macro_f1": float(f1_score(yy, pred[m], average="macro")),
            f"{view}_ece": expected_calibration_error(conf, ok), f"{view}_mce": max_calibration_error(conf, ok),
            f"{view}_brier": brier_score_multiclass(proba[m], yy, classes),
            f"{view}_mean_conf": float(conf.mean()),
            f"{view}_thr": sel["threshold"], f"{view}_coverage_at_target": sel["coverage"],
            f"{view}_err_at_target": sel["routing_error_rate"], f"{view}_auto": sel["auto_routed"],
            f"{view}_target_achieved": bool(sel["target_achieved"]),
        })
    out["top2_accuracy_all"] = top_k_accuracy(proba, y, classes, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--reports-dir", default="reports/phase4")
    ap.add_argument("--config", default="config/routing_config.json")
    ap.add_argument("--similarity", default=None)
    ap.add_argument("--quick", action="store_true", help="smoke test: only the first 2 candidates")
    ap.add_argument("--legacy-v1", action="store_true", help="allow overwriting the v2 model/config with the v1 pipeline")
    args = ap.parse_args()
    try:
        v2 = json.loads(Path(args.config).read_text(encoding="utf-8")).get("version", 1) >= 2
    except FileNotFoundError:
        v2 = False
    if v2 and not args.legacy_v1:
        sys.exit("The config is for the robust v2 model; this script would overwrite it with v1. Use scripts/build_robust_model.py, or pass --legacy-v1.")
    data_dir, art, rep = Path(args.data_dir), Path(args.artifacts_dir), Path(args.reports_dir)
    rep.mkdir(parents=True, exist_ok=True)

    tr, va, split_files = load_splits(data_dir)
    cols = ["subject", "body"]
    Xtr, ytr, Xva, yva = tr[cols], tr["queue"].to_numpy(), va[cols], va["queue"].to_numpy()
    labels = get_labels(data_dir, tr["queue"])
    sim_path = Path(args.similarity) if args.similarity else data_dir / "similarity_to_train_val_test.csv"
    sim = pd.read_csv(sim_path).set_index("ticket_id")["max_cosine_to_train"]
    real = (va["ticket_id"].map(sim).to_numpy() < 0.50)
    split_sha = dataset_fingerprint(*split_files)
    print(f"train {len(tr)} | val {len(va)} | realistic slice {int(real.sum())} ({real.mean():.1%}) | split {split_sha}", flush=True)

    # ---- strict groups inside train -> calibration folds (text only) -----------------------------------------
    strict = compute_strict_groups((tr["subject"].fillna("") + " " + tr["body"].fillna("")).str.lower(), 0.50)
    pd.DataFrame({"ticket_id": tr["ticket_id"], "group_id_strict_050": strict}).to_csv(data_dir / "train_groups_strict_050.csv", index=False)
    splits = grouped_splits(ytr, strict)
    print(f"strict groups: {len(set(strict))} (largest {np.bincount(strict).max()}) | fold sizes {[len(t) for _, t in splits]}", flush=True)

    meta = json.loads((art / "candidates.json").read_text())
    cands = meta["candidates"][:2] if args.quick else meta["candidates"]
    rows, store = [], {}
    for c in cands:
        t0 = time.time()
        base = load_pipeline(c["file"] if Path(c["file"]).exists() else art / "candidates" / Path(c["file"]).name)
        unfitted = build_pipeline(make_classifier(c["family"], c["params"]), **FEATURES[c["features"]])
        for method in METHODS:
            if method == "raw" and not hasattr(base, "predict_proba"):
                continue  # LinearSVC has no probabilities
            est = base if method == "raw" else calibrate(unfitted, base, Xtr, ytr, splits, method)
            proba = np.asarray(est.predict_proba(Xva))
            classes = list(est.classes_)
            assert classes == list(labels), "class order differs from the fixed label list"
            pred = np.asarray(classes)[proba.argmax(axis=1)]
            m = metrics_for(proba, pred, yva, classes, real)
            rows.append(dict(run=c["run"], family=c["family"], role=c["role"], method=method, **m))
            store[(c["run"], method)] = (est, proba, pred)
        print(f"{c['run']:36s} done in {time.time() - t0:.0f}s", flush=True)

    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(rep / "calibration_comparison.csv", index=False)

    # ---- selection (protocol rules 2-3) -------------------------------------------------------------------------
    elig = comp[comp["method"] != "raw"].copy()
    best_cov = elig["real_coverage_at_target"].max()
    tied = elig[elig["real_coverage_at_target"] >= best_cov - TIE_COVERAGE]
    chosen = tied.sort_values(["real_ece", "real_macro_f1"], ascending=[True, False]).iloc[0]
    run, method = chosen["run"], chosen["method"]
    est, proba, pred = store[(run, method)]
    conf, ok = proba.max(axis=1), pred == yva
    print(f"\nSELECTED: {run} + {method} | realistic coverage {chosen['real_coverage_at_target']:.3f} at threshold {chosen['real_thr']}", flush=True)

    sel = select_threshold(conf[real], ok[real])
    thr = float(sel["threshold"])
    pd.DataFrame([dict(rank=i + 1, **r) for i, (_, r) in enumerate(
        elig.sort_values("real_coverage_at_target", ascending=False)[
            ["run", "method", "real_thr", "real_coverage_at_target", "real_err_at_target", "real_auto", "real_ece",
             "real_macro_f1", "all_ece"]].iterrows())]).round(4).to_csv(rep / "selection_ranking.csv", index=False)

    # ---- reports for the selected model -----------------------------------------------------------------------
    views = {"all": np.ones(len(yva), bool), "realistic": real}
    final_rows = []
    for name, m in views.items():
        r = routing_metrics(conf[m], ok[m], thr); r["view"] = name; final_rows.append(r)
        threshold_table(conf[m], ok[m]).to_csv(rep / f"threshold_table_{name}.csv", index=False)
        tabs = per_class_routing(yva[m], pred[m], conf[m], thr, labels)
        tabs["by_true_queue"].round(4).to_csv(rep / f"per_class_routing_by_true_queue_{name}.csv", index=False)
        tabs["by_predicted_queue"].round(4).to_csv(rep / f"per_class_routing_by_predicted_queue_{name}.csv", index=False)
    pd.DataFrame(final_rows).round(4).to_csv(rep / "routing_at_selected_threshold.csv", index=False)

    for (r_, m_), (_, pr_, pd_) in store.items():
        if r_ == run and m_ in ("raw", method):
            plot_reliability(pr_.max(axis=1)[real], (pd_ == yva)[real], rep / f"reliability_{r_}_{m_}_realistic.png",
                             f"{r_} - {m_} (validation, realistic slice)")
            plot_reliability(pr_.max(axis=1), pd_ == yva, rep / f"reliability_{r_}_{m_}_all.png",
                             f"{r_} - {m_} (validation, all tickets)")
    curves = {f"{r_[:22]}|{m_}": (pr_.max(axis=1)[real], (pd_ == yva)[real]) for (r_, m_), (_, pr_, pd_) in store.items() if m_ != "raw"}
    plot_risk_coverage(curves, rep / "risk_coverage_realistic_all_candidates.png", "Validation, realistic slice: routing error vs coverage")
    plot_risk_coverage({"all tickets": (conf, ok), "realistic slice": (conf[real], ok[real])}, rep / "risk_coverage_selected.png",
                       f"Selected: {run} + {method}")

    p_, r_, f_, s_ = precision_recall_fscore_support(yva, pred, labels=labels, zero_division=0)
    pd.DataFrame(dict(queue=labels, precision=p_, recall=r_, f1=f_, support=s_)).round(4).to_csv(rep / "per_class_metrics_validation.csv", index=False)

    # ---- freeze: final artifact + config (validation metrics only) ------------------------------------------------
    save_pipeline(est, art / "final_model.joblib", metadata=dict(
        labels=labels, run=run, calibration_method=method, calibrated=True, split_sha256=split_sha,
        fitted_on="train only", near_duplicate_threshold=0.90, strict_group_threshold=0.50))
    (art / "label_classes.json").write_text(json.dumps(labels, indent=2))
    val_metrics = {k: (None if pd.isna(v) else v) for k, v in chosen.to_dict().items() if k not in ("run", "family", "role", "method")}
    save_routing_config(dict(
        version=1, threshold=thr, calibration_method=method, model_run=run,
        model_path="artifacts/final_model.joblib", labels_path="artifacts/label_classes.json",
        split_sha256=split_sha, near_duplicate_threshold=0.90,
        slice_definition="realistic = max_cosine_to_train < 0.50", selection_rule="docs/phase4_protocol.md",
        target_max_routing_error=0.05, min_auto_routed_for_selection=30, target_achieved_on_validation_realistic=bool(sel["target_achieved"]),
        validation_metrics=dict(selected_threshold_row=final_rows, calibration_and_routing=val_metrics),
        test_metrics=None, created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")), args.config)
    print("\nconfig written:", args.config, "| threshold", thr, "| target achieved on realistic val:", bool(sel["target_achieved"]), flush=True)


if __name__ == "__main__":
    main()
