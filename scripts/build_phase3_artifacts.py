"""Build the complete Phase 3 deliverables from the model-comparison table.

Input : model_comparison.csv written by run_model_comparison.py (41 runs, grouped 5-fold CV + validation)
        and the shared train.csv / val.csv (+ optional similarity_to_train_val_test.csv).
Output: candidate pipelines (.joblib), candidates.json, best_model.joblib, label_classes.json, per-class tables,
        confusion matrices, val_scores, probability_support.csv, small/similar-class analysis,
        results by similarity-to-train slice, reproduction check.
Nothing here reads test.csv.

Usage:
    python scripts/build_phase3_artifacts.py --results reports/model_comparison.csv --data-dir data \
        --reports-dir reports --artifacts-dir artifacts
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from triageai.data import get_labels, load_splits
from triageai.evaluation import (expected_calibration_error, plot_confusion, select_candidates,
                                 top_k_accuracy)
from triageai.model import build_pipeline, save_pipeline

RANDOM_STATE = 42
FEATURES = {"uni": dict(ngram_range=(1, 1), stop_words="english"),
            "uni_bi": dict(ngram_range=(1, 2), stop_words="english")}
PROBA = {"Dummy": ("predict_proba (class priors, strategy='prior')", "baseline: probabilities = class frequencies"),
         "NaiveBayes": ("predict_proba", "over-confident in practice; check ECE, calibrate"),
         "LogReg": ("predict_proba", "usually best-calibrated raw model; still check ECE"),
         "LogReg_balanced": ("predict_proba", "class_weight shifts probabilities toward small classes; check ECE, calibrate"),
         "LinearSVC": ("decision_function only", "NO predict_proba: must go through CalibratedClassifierCV")}
SIMILAR = ["Technical Support", "Product Support", "Customer Service", "IT Support"]
SLICES = [("all", -1.0, 1.1), ("realistic (<0.50)", -1.0, 0.5), ("0.50-0.70", 0.5, 0.7), ("0.70-0.90", 0.7, 0.9)]


def _table(df):
    """Markdown table if 'tabulate' is installed, plain text otherwise."""
    try:
        return df.to_markdown()
    except ImportError:
        return df.to_string()


def make_clf(family, params):
    if family == "Dummy":
        return DummyClassifier(strategy="prior")
    if family == "NaiveBayes":
        return MultinomialNB(**params)
    if family == "LogReg":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **params)
    if family == "LogReg_balanced":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced", **params)
    return LinearSVC(max_iter=5000, random_state=RANDOM_STATE, **params)


def evaluate(row, Xtr, ytr, Xva, yva, labels):
    """Fit on train, score on validation. Returns pipeline, predictions, scores, is_proba, metrics."""
    params = json.loads(row["params"])
    pipe = build_pipeline(make_clf(row["family"], params), **FEATURES[row["features"]]).fit(Xtr, ytr)
    pred = pipe.predict(Xva)
    is_proba = hasattr(pipe, "predict_proba")
    scores = pipe.predict_proba(Xva) if is_proba else pipe.decision_function(Xva)
    classes = list(pipe.classes_)
    assert classes == list(labels), "class order differs from label_classes.json"
    m = dict(val_macro_f1=f1_score(yva, pred, average="macro"), weighted_f1=f1_score(yva, pred, average="weighted"),
             accuracy=accuracy_score(yva, pred), top2_accuracy=top_k_accuracy(scores, yva, classes, 2))
    if is_proba:
        conf = scores.max(axis=1)
        m["val_ece_15bin_uncalibrated"] = expected_calibration_error(conf, pred == yva.to_numpy())
        m["val_mean_confidence"] = float(conf.mean())
    return pipe, pred, scores, is_proba, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="reports/model_comparison.csv")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--similarity", default=None,
                    help="similarity_to_train_val_test.csv (default: <data-dir>/similarity_to_train_val_test.csv)")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--alternate-families", nargs="*", default=["LogReg_balanced", "LinearSVC"],
                    help="families that also get the 'one CV-std' alternate as an extra candidate")
    args = ap.parse_args()
    reports, artifacts = Path(args.reports_dir), Path(args.artifacts_dir)
    (artifacts / "candidates").mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)

    tr, va, split_files = load_splits(args.data_dir)
    cols = ["subject", "body"]
    Xtr, ytr, Xva, yva = tr[cols], tr["queue"], va[cols], va["queue"]
    labels = get_labels(args.data_dir, ytr)
    from triageai.mlflow_utils import dataset_fingerprint
    split_sha = dataset_fingerprint(*split_files)
    res = pd.read_csv(args.results)
    res = res[[c for c in res.columns if c != "stop_words"]]
    sim_path = Path(args.similarity) if args.similarity else Path(args.data_dir) / "similarity_to_train_val_test.csv"
    sim = pd.read_csv(sim_path) if sim_path.exists() else None

    # ---- candidates: best grouped-CV macro-F1 per family (official) + regularised alternates --------------
    pool = res[res["family"] != "Dummy"]
    official = pool.sort_values("cv_macro_f1_mean", ascending=False).groupby("family", as_index=False).head(1).copy()
    official["role"] = "official (best CV per family)"
    alt = select_candidates(res)
    alt = alt[alt["family"].isin(args.alternate_families) & ~alt["run"].isin(official["run"])].copy()
    alt["role"] = "alternate (most regularised within 1 CV-std)"
    cands = pd.concat([official, alt[[c for c in alt.columns if c in official.columns]]], ignore_index=True)

    # ---- refit, evaluate, save --------------------------------------------------------------------------
    store, check = {}, []
    for _, r in cands.iterrows():
        pipe, pred, scores, is_proba, m = evaluate(r, Xtr, ytr, Xva, yva, labels)
        store[r["run"]] = (pred, scores, is_proba)
        for k in ("val_macro_f1", "accuracy", "top2_accuracy", "val_ece_15bin_uncalibrated"):
            if k in m and pd.notna(r.get(k)):
                check.append(dict(run=r["run"], metric=k, table_value=float(r[k]), rebuilt=round(m[k], 4),
                                  abs_diff=round(abs(m[k] - float(r[k])), 4)))
        save_pipeline(pipe, artifacts / "candidates" / f"{r['run']}.joblib",
                      metadata=dict(labels=labels, run=r["run"], role=r["role"], family=r["family"],
                                    features=r["features"], params=json.loads(r["params"]), calibrated=False,
                                    split_sha256=split_sha, val_macro_f1=float(r["val_macro_f1"]),
                                    cv_macro_f1_mean=float(r["cv_macro_f1_mean"])))
        print(f"fitted {r['run']:36s} val F1 {m['val_macro_f1']:.4f}  ({r['role'][:8]})", flush=True)
    pd.DataFrame(check).to_csv(reports / "reproduction_check.csv", index=False)

    cands = cands.sort_values(["role", "val_macro_f1"], ascending=[True, False]).reset_index(drop=True)
    off = cands[cands["role"].str.startswith("official")].sort_values("val_macro_f1", ascending=False)
    best = off.iloc[0]["run"]
    pipe_best = joblib.load(artifacts / "candidates" / f"{best}.joblib")["pipeline"]
    save_pipeline(pipe_best, artifacts / "best_model.joblib",
                  metadata=dict(labels=labels, run=best, calibrated=False, split_sha256=split_sha,
                                note="best official candidate by validation macro-F1; NOT the final model (Phase 4 decides)"))
    (artifacts / "label_classes.json").write_text(json.dumps(labels, indent=2))
    (artifacts / "candidates.json").write_text(json.dumps(dict(
        labels=labels, split_sha256=split_sha,
        note="Uncalibrated pipelines fitted on train only. Calibrate on train with group-aware CV in Phase 4.",
        candidates=[dict(run=r["run"], role=r["role"], family=r["family"], features=r["features"],
                         params=json.loads(r["params"]), val_macro_f1=float(r["val_macro_f1"]),
                         cv_macro_f1_mean=float(r["cv_macro_f1_mean"]), top2_accuracy=float(r["top2_accuracy"]),
                         probability_support=PROBA[r["family"]][0], calibration_note=PROBA[r["family"]][1],
                         file=f"artifacts/candidates/{r['run']}.joblib", calibrated=False)
                    for _, r in cands.iterrows()]), indent=2))

    # ---- reports ------------------------------------------------------------------------------------------
    res["stop_words"] = "english"
    res.round(4).to_csv(reports / "model_comparison.csv", index=False)
    cands.drop(columns=[c for c in ("sec",) if c in cands.columns]).round(4).to_csv(reports / "candidates.csv", index=False)
    pd.DataFrame([dict(model=k, probability_support=v[0], calibration=v[1]) for k, v in PROBA.items()]) \
        .to_csv(reports / "probability_support.csv", index=False)

    pc, wide, err_rows, slice_rows = [], {}, [], []
    sim_by_id = sim.set_index("ticket_id")["max_cosine_to_train"] if sim is not None else None
    for _, r in cands.iterrows():
        run = r["run"]; pred, scores, is_proba = store[run]
        p, rc, f, n = precision_recall_fscore_support(yva, pred, labels=labels, zero_division=0)
        pc += [dict(run=run, queue=q, precision=pi, recall=ri, f1=fi, support=int(ni)) for q, pi, ri, fi, ni in zip(labels, p, rc, f, n)]
        wide[run] = dict(zip(labels, f))
        plot_confusion(yva, pred, labels, f"Validation confusion matrix - {run}", reports / f"confusion_matrix_{run}.png")
        cm = pd.crosstab(yva, pd.Series(pred, name="predicted_as"))
        pairs = [(a, b, int(cm.loc[a, b])) for a in cm.index for b in cm.columns if a != b and cm.loc[a, b] > 0]
        pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:10], columns=["true_queue", "predicted_as", "tickets"]) \
            .to_csv(reports / f"top_confusions_{run}.csv", index=False)
        wrong = pred != yva.to_numpy()
        inside = np.isin(yva.to_numpy()[wrong], SIMILAR) & np.isin(pred[wrong], SIMILAR)
        err_rows.append(dict(run=run, errors=int(wrong.sum()), errors_inside_similar_4=int(inside.sum()),
                             share_inside_similar_4_pct=round(inside.mean() * 100, 1)))
        if sim_by_id is not None:
            s_va = va["ticket_id"].map(sim_by_id).to_numpy()
            for name, lo, hi in SLICES:
                m = (s_va >= lo) & (s_va < hi)
                if m.sum() > 0:
                    slice_rows.append(dict(run=run, slice=name, tickets=int(m.sum()), share_pct=round(m.mean() * 100, 1),
                                           accuracy=round(accuracy_score(yva[m], pred[m]), 4),
                                           macro_f1=round(f1_score(yva[m], pred[m], average="macro"), 4)))
        if is_proba:
            order = np.argsort(-scores, axis=1); cl = np.array(labels)
            pd.DataFrame({"ticket_id": va["ticket_id"], "true_queue": yva.to_numpy(), "pred": pred,
                          "confidence": scores.max(axis=1).round(6), "top1": cl[order[:, 0]], "top2": cl[order[:, 1]]}) \
                .to_csv(reports / f"val_scores_{run.replace('.', '_')}.csv", index=False)
    pcd = pd.DataFrame(pc); pcd.round(4).to_csv(reports / "per_class_candidates.csv", index=False)
    pd.DataFrame(wide).round(4).rename_axis("queue").to_csv(reports / "per_class_f1_wide.csv")
    if slice_rows:
        pd.DataFrame(slice_rows).to_csv(reports / "results_by_similarity_slice.csv", index=False)

    # ---- small / similar classes analysis (plan item 9) --------------------------------------------------
    sup = pcd[pcd["run"] == cands.iloc[0]["run"]].set_index("queue")["support"]
    small = [q for q in labels if sup[q] < 150]
    piv_f1 = pcd.pivot(index="queue", columns="run", values="f1").loc[labels]
    piv_rc = pcd.pivot(index="queue", columns="run", values="recall").loc[labels]
    lines = ["# Small and similar classes (validation)", "",
             f"Small classes (validation support < 150): {', '.join(f'{q} ({sup[q]})' for q in small)}.", "",
             "## F1 per class", "", _table(piv_f1.round(3).assign(support=sup)), "",
             "## Recall of the small classes", "", piv_rc.loc[small].round(3).to_string(), "",
             f"## Errors inside the four overlapping queues ({', '.join(SIMILAR)})", "",
             pd.DataFrame(err_rows).to_string(index=False), ""]
    (reports / "small_and_similar_classes_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nBest official candidate by val macro-F1:", best)
    print(pd.DataFrame(check).groupby("metric")["abs_diff"].max().to_string())


if __name__ == "__main__":
    main()
