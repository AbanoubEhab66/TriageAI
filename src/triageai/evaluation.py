"""Evaluation helpers shared by all phases (one definition of every metric).

ECE is defined ONCE here (top-label confidence, equal-width bins) so Raw and Calibrated
probabilities are always compared with exactly the same formula.
"""
import json

import numpy as np
import pandas as pd

DEFAULT_ECE_BINS = 15


def expected_calibration_error(confidence, correct, n_bins=DEFAULT_ECE_BINS):
    """Top-label ECE: sum over bins of (bin share) * |accuracy - mean confidence|."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        in_bin = (confidence >= lo if i == 0 else confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def top_k_accuracy(scores, y_true, classes, k=2):
    """scores: (n_samples, n_classes) probabilities or decision values; classes: column order."""
    classes = np.asarray(classes)
    top = np.argsort(-np.asarray(scores), axis=1)[:, :k]
    return float(np.mean([t in set(classes[row]) for t, row in zip(y_true, top)]))


def select_candidates(runs, rule_label=None):
    """Pre-declared rule: per family, take the run with the best CV macro-F1, then pick the MOST
    REGULARISED run (smallest C / largest alpha) whose CV macro-F1 is within ONE CV-std of that best.

    Why: differences smaller than the CV noise are not real, and more regularised models give
    better-behaved probabilities (important for routing). It also avoids picking the edge of the grid.
    `runs` needs: run, family, params (JSON string) or param_value, cv_macro_f1_mean, cv_macro_f1_std.
    """
    runs = runs.copy()
    if "param_value" not in runs.columns:
        runs["param_value"] = runs["params"].map(lambda s: next(iter(json.loads(s).values()), None))
    picks = []
    for family, g in runs[runs["family"] != "Dummy"].groupby("family"):
        best = g.loc[g["cv_macro_f1_mean"].idxmax()]
        eligible = g[g["cv_macro_f1_mean"] >= best["cv_macro_f1_mean"] - best["cv_macro_f1_std"]]
        pick = (eligible.loc[eligible["param_value"].idxmax()] if family == "NaiveBayes"
                else eligible.loc[eligible["param_value"].idxmin()]).copy()
        pick["why_selected"] = (rule_label or
                                f"most regularised run within 1 CV-std of the family's best CV macro-F1 "
                                f"(best CV run: {best['run']})")
        picks.append(pick)
    out = pd.DataFrame(picks).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    out.insert(0, "rank_val", range(1, len(out) + 1))
    return out.drop(columns=["param_value"])


def plot_confusion(y_true, y_pred, labels, title, path):
    """Row-normalised confusion matrix with readable labels (class support in the row labels)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    norm = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float), where=support[:, None] > 0)
    ylabels = [f"{lab} (n={n})" for lab, n in zip(labels, support)]
    fig, ax = plt.subplots(figsize=(12, 9))
    disp = ConfusionMatrixDisplay(norm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False, xticks_rotation=45)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(ylabels)
    ax.set_title(title)
    ax.set_xlabel("Predicted queue")
    ax.set_ylabel("True queue (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
# Calibration and routing metrics (Phase 4). Definitions are fixed here and used for Raw, Calibrated, Val, Test.
# ----------------------------------------------------------------------------------------------------------
THRESHOLD_GRID = np.round(np.arange(0.30, 1.0001, 0.01), 2)


def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n. Returns (low, high); (nan, nan) when n == 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def max_calibration_error(confidence, correct, n_bins=DEFAULT_ECE_BINS):
    """MCE: the largest |accuracy - mean confidence| over non-empty bins (same bins as ECE)."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    worst = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        in_bin = (confidence >= lo if i == 0 else confidence > lo) & (confidence <= hi)
        if in_bin.any():
            worst = max(worst, abs(correct[in_bin].mean() - confidence[in_bin].mean()))
    return float(worst)


def brier_score_multiclass(proba, y_true, classes):
    """Mean over tickets of sum_k (p_k - 1[y = k])^2 (0 = perfect, 2 = worst)."""
    proba = np.asarray(proba, float)
    idx = {c: i for i, c in enumerate(classes)}
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(proba)), [idx[v] for v in y_true]] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def routing_metrics(confidence, correct, threshold):
    """AUTO if confidence >= threshold.  Coverage = auto / all;  Routing Error = wrong auto / auto;
    Human Review Rate = 1 - coverage;  95% Wilson CI on the routing error."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    auto = confidence >= threshold
    n, n_auto = len(confidence), int(auto.sum())
    errors = int((~correct[auto]).sum())
    lo, hi = wilson_interval(errors, n_auto)
    return dict(threshold=float(threshold), tickets=n, auto_routed=n_auto, auto_errors=errors,
                coverage=n_auto / n if n else float("nan"),
                routing_error_rate=errors / n_auto if n_auto else float("nan"),
                human_review_rate=1 - n_auto / n if n else float("nan"),
                error_ci_low=lo, error_ci_high=hi)


def threshold_table(confidence, correct, thresholds=THRESHOLD_GRID):
    return pd.DataFrame([routing_metrics(confidence, correct, t) for t in thresholds])


def select_threshold(confidence, correct, max_error=0.05, min_auto=30, thresholds=THRESHOLD_GRID):
    """Pre-declared rule: the LOWEST threshold on the grid (= highest coverage) whose routing error is
    <= max_error, requiring at least `min_auto` auto-routed tickets so the estimate is not just noise.
    If none qualifies the target is reported as NOT achieved and the closest result is returned
    (lowest routing error among thresholds with >= min_auto tickets); the target itself is never changed."""
    table = threshold_table(confidence, correct, thresholds)
    eligible = table[table["auto_routed"] >= min_auto]
    ok = eligible[eligible["routing_error_rate"] <= max_error]
    if len(ok):
        row = ok.sort_values("threshold").iloc[0]
        achieved = True
    elif len(eligible):
        row = eligible.sort_values(["routing_error_rate", "threshold"], ascending=[True, True]).iloc[0]
        achieved = False
    else:  # fewer than min_auto tickets even at the highest threshold
        row = table.sort_values("threshold").iloc[-1]
        achieved = False
    out = row.to_dict()
    out["target_max_error"], out["min_auto"], out["target_achieved"] = max_error, min_auto, achieved
    return out


def per_class_routing(y_true, pred, confidence, threshold, labels):
    """Two tables at one threshold: by TRUE queue (how much of each queue is auto-routed and how often those
    auto-routed tickets are wrong) and by PREDICTED queue (how reliable auto-routing INTO each queue is)."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    auto = np.asarray(confidence, float) >= threshold
    wrong = y_true != pred
    out = {}
    for name, key in (("by_true_queue", y_true), ("by_predicted_queue", pred)):
        rows = []
        for q in labels:
            in_q = key == q
            n_q, n_auto = int(in_q.sum()), int((in_q & auto).sum())
            errs = int((in_q & auto & wrong).sum())
            lo, hi = wilson_interval(errs, n_auto)
            rows.append(dict(queue=q, tickets=n_q, auto_routed=n_auto, auto_errors=errs,
                             coverage=n_auto / n_q if n_q else float("nan"),
                             routing_error_rate=errs / n_auto if n_auto else float("nan"),
                             error_ci_low=lo, error_ci_high=hi))
        out[name] = pd.DataFrame(rows)
    return out


def plot_reliability(confidence, correct, path, title, n_bins=10):
    """Reliability diagram: mean confidence vs observed accuracy per bin (bar width ~ bin, labels = counts)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    xs, accs, counts = [], [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (confidence >= lo if i == 0 else confidence > lo) & (confidence <= hi)
        if m.any():
            xs.append(confidence[m].mean()); accs.append(correct[m].mean()); counts.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.plot(xs, accs, "o-", color="#1f77b4", label="model")
    for x, a, c in zip(xs, accs, counts):
        ax.annotate(str(c), (x, a), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("mean confidence"); ax.set_ylabel("accuracy"); ax.set_title(title, fontsize=9); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_risk_coverage(curves, path, title, max_error=0.05):
    """curves: {label: (confidence, correct)} -> routing error (selective risk) vs coverage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, (conf, correct) in curves.items():
        order = np.argsort(-np.asarray(conf, float))
        c = np.asarray(correct, float)[order]
        k = np.arange(1, len(c) + 1)
        ax.plot(k / len(c), 1 - np.cumsum(c) / k, label=label, linewidth=1.2)
    ax.axhline(max_error, color="red", linestyle="--", linewidth=0.8, label=f"target error {max_error:.0%}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("coverage (share of tickets auto-routed)"); ax.set_ylabel("routing error among auto-routed")
    ax.set_title(title, fontsize=10); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
