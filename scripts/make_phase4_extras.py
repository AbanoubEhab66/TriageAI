"""Part 1 of Phase 4 (model evaluation) for the FROZEN final model, on VALIDATION only.

Writes: confusion matrix, top confusions, errors inside the four overlapping queues, small-class warnings.
Usage: python scripts/make_phase4_extras.py --data-dir data --artifacts-dir artifacts --reports-dir reports/phase4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from triageai.data import load_splits
from triageai.evaluation import plot_confusion, top_k_accuracy, wilson_interval
from triageai.model import load_pipeline

SIMILAR = ["Technical Support", "Product Support", "Customer Service", "IT Support"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--reports-dir", default="reports/phase4")
    args = ap.parse_args()
    rep = Path(args.reports_dir); rep.mkdir(parents=True, exist_ok=True)
    _, va, _ = load_splits(args.data_dir)
    model, meta = load_pipeline(Path(args.artifacts_dir) / "final_model.joblib", return_metadata=True)
    labels = meta["labels"]
    sim = pd.read_csv(Path(args.data_dir) / "similarity_to_train_val_test.csv").set_index("ticket_id")["max_cosine_to_train"]
    real = va["ticket_id"].map(sim).to_numpy() < 0.50
    y = va["queue"].to_numpy()
    proba = np.asarray(model.predict_proba(va[["subject", "body"]]))
    pred = np.asarray(labels)[proba.argmax(axis=1)]

    plot_confusion(y, pred, labels, f"Validation confusion matrix - final model ({meta['run']} + {meta['calibration_method']})",
                   rep / "confusion_matrix_final_validation.png")
    plot_confusion(y[real], pred[real], labels, "Validation confusion matrix - realistic slice",
                   rep / "confusion_matrix_final_validation_realistic.png")
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred"))
    pairs = [(a, b, int(cm.loc[a, b])) for a in cm.index for b in cm.columns if a != b and cm.loc[a, b] > 0]
    pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:12], columns=["true_queue", "predicted_as", "tickets"]).to_csv(rep / "top_confusions_final_validation.csv", index=False)

    wrong = pred != y
    inside = np.isin(y[wrong], SIMILAR) & np.isin(pred[wrong], SIMILAR)
    rows = []
    for name, m in (("all", np.ones(len(y), bool)), ("realistic", real)):
        w = wrong & m
        ins = np.isin(y[w], SIMILAR) & np.isin(pred[w], SIMILAR)
        rows.append(dict(view=name, tickets=int(m.sum()), errors=int(w.sum()), errors_inside_overlapping_4=int(ins.sum()),
                         share_pct=round(ins.mean() * 100, 1) if w.sum() else float("nan"),
                         top2_accuracy=round(top_k_accuracy(proba[m], y[m], labels, 2), 4)))
    pd.DataFrame(rows).to_csv(rep / "error_analysis_final_validation.csv", index=False)

    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    rec = []
    for q, pi, ri, fi, si in zip(labels, p, r, f, s):
        lo, hi = wilson_interval(round(ri * si), si)
        rec.append(dict(queue=q, support=int(si), precision=round(pi, 3), recall=round(ri, 3), f1=round(fi, 3),
                        recall_ci_low=round(lo, 3), recall_ci_high=round(hi, 3),
                        warning="few validation tickets: wide interval, read with care" if si < 100 else ""))
    pd.DataFrame(rec).to_csv(rep / "strengths_weaknesses_final_validation.csv", index=False)
    print("extras written to", rep)


if __name__ == "__main__":
    main()
