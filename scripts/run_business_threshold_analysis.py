"""Business-oriented threshold analysis on VALIDATION ONLY (addendum v2 to docs/phase4_protocol.md).

Uses the frozen model (LogReg balanced C=300 + temperature scaling). Nothing is retrained, recalibrated or changed.
Never reads test.csv. The similarity file also contains test rows: they are filtered out and not used.

Usage: python scripts/run_business_threshold_analysis.py --data-dir data --artifacts-dir artifacts --reports-dir reports/phase4_business
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from triageai.data import load_splits
from triageai.evaluation import wilson_interval
from triageai.model import load_pipeline

THRESHOLDS = [0.78, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50]
RANGES = [("<0.50", -1.0, 0.5), ("0.50-0.70", 0.5, 0.7), ("0.70-0.90", 0.7, 0.9)]
VOLUMES = [10_000, 20_000, 50_000, 100_000]
# ---- scenario ASSUMPTIONS (not company data) ------------------------------------------------------------------
MINUTES_PER_TICKET, HOURLY_COST, COST_PER_WRONG, OPERATING_COST = 3.0, 8.0, 5.0, 150.0
COST_PER_TICKET = MINUTES_PER_TICKET / 60 * HOURLY_COST          # $0.40 of manual classification time per ticket
HOURS_PER_FTE_MONTH = 160.0
WRONG_COST_SENSITIVITY = [2.0, 5.0, 10.0, 20.0]


def metrics(conf, ok, thr):
    auto = conf >= thr
    n, a = len(conf), int(auto.sum())
    w = int((~ok[auto]).sum())
    lo, hi = wilson_interval(w, a)
    return dict(tickets=n, auto_routed=a, human_review=n - a, correct_auto=a - w, wrong_auto=w,
                coverage=a / n if n else np.nan, routing_error=w / a if a else np.nan, ci_low=lo, ci_high=hi)


def net_benefit(coverage, error, volume, wrong_cost=COST_PER_WRONG, count_wrong_as_saved=True):
    """Monthly net benefit. A (count_wrong_as_saved=True): every auto-routed ticket saves manual time (assignment text).
    B (False): a wrong route saves nothing (it is re-handled), only correct routes save time. Both subtract wrong-route cost and operating cost."""
    auto = volume * coverage
    wrong = auto * error
    saved = (auto if count_wrong_as_saved else auto - wrong) * COST_PER_TICKET
    return saved - wrong * wrong_cost - OPERATING_COST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--reports-dir", default="reports/phase4_business")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    rep = Path(args.reports_dir); rep.mkdir(parents=True, exist_ok=True)

    _, va, _ = load_splits(args.data_dir)                      # train.csv + val.csv only
    model, meta = load_pipeline(Path(args.artifacts_dir) / "final_model.joblib", return_metadata=True)
    labels = meta["labels"]
    sim_all = pd.read_csv(Path(args.data_dir) / "similarity_to_train_val_test.csv")
    sim = sim_all[sim_all["split"] == "val"].set_index("ticket_id")["max_cosine_to_train"]   # validation rows only
    s = va["ticket_id"].map(sim).to_numpy()
    assert not np.isnan(s).any(), "missing similarity for some validation tickets"
    assert (s < 0.90).all(), "validation tickets with similarity >= 0.90 should not exist at threshold 0.90"

    proba = np.asarray(model.predict_proba(va[["subject", "body"]]))
    assert list(model.classes_) == list(labels)
    pred = np.asarray(labels)[proba.argmax(axis=1)]
    y = va["queue"].to_numpy()
    conf, ok = proba.max(axis=1), pred == y
    n = len(y)
    masks = {"all": np.ones(n, bool), **{name: (s >= lo) & (s < hi) for name, lo, hi in RANGES}}
    print(f"validation tickets {n} | model {meta['run']} + {meta['calibration_method']} | overall accuracy {ok.mean():.4f}")

    # ---- sanity check against the Phase 4 numbers -------------------------------------------------------------------
    chk = metrics(conf, ok, 0.78); chk_r = metrics(conf[masks["<0.50"]], ok[masks["<0.50"]], 0.78)
    print("reproduction at 0.78: all", chk["auto_routed"], chk["wrong_auto"], "| realistic", chk_r["auto_routed"], chk_r["wrong_auto"])

    # ---- Part A: similarity distribution and confidence ---------------------------------------------------------------
    rows, edges = [], [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    dist = []
    for name, m in masks.items():
        c, o = conf[m], ok[m]
        hi_m = c >= 0.78
        lo_a, hi_a = wilson_interval(int(o.sum()), int(m.sum()))
        rows.append(dict(range=name, tickets=int(m.sum()), pct_of_validation=round(m.mean() * 100, 1), accuracy=o.mean(),
                         accuracy_ci_low=lo_a, accuracy_ci_high=hi_a, mean_conf=c.mean(), median_conf=np.median(c), std_conf=c.std(ddof=1),
                         p10_conf=np.quantile(c, 0.1), p90_conf=np.quantile(c, 0.9),
                         tickets_conf_ge_078=int(hi_m.sum()), pct_conf_ge_078=hi_m.mean() * 100,
                         correct_among_ge_078=int(o[hi_m].sum()), wrong_among_ge_078=int((~o[hi_m]).sum()),
                         accuracy_among_ge_078=o[hi_m].mean() if hi_m.any() else np.nan,
                         accuracy_among_lt_078=o[~hi_m].mean() if (~hi_m).any() else np.nan))
        counts, _ = np.histogram(c, bins=edges)
        dist.append(dict(range=name, **{f"[{a:.1f},{min(b, 1.0):.1f})": int(k) for a, b, k in zip(edges[:-1], edges[1:], counts)}))
    pd.DataFrame(rows).round(4).to_csv(rep / "similarity_confidence_summary.csv", index=False)
    pd.DataFrame(dist).to_csv(rep / "confidence_distribution_by_range.csv", index=False)

    # ---- Part B: threshold analysis (overall and by range) ------------------------------------------------------------
    t_rows = [dict(view=v, threshold=t, **metrics(conf[m], ok[m], t)) for v, m in masks.items() for t in THRESHOLDS]
    tab = pd.DataFrame(t_rows)
    tab[tab["view"] == "all"].drop(columns="view").round(4).to_csv(rep / "threshold_comparison_overall.csv", index=False)
    tab[tab["view"] != "all"].round(4).to_csv(rep / "threshold_comparison_by_range.csv", index=False)

    # tickets added by each step down from the previous threshold: how reliable are the EXTRA auto-routes?
    inc = []
    for prev, t in zip(THRESHOLDS[:-1], THRESHOLDS[1:]):
        for v, m in masks.items():
            add = m & (conf >= t) & (conf < prev)
            k, w = int(add.sum()), int((~ok[add]).sum())
            lo, hi = wilson_interval(w, k)
            inc.append(dict(step=f"{prev:.2f}->{t:.2f}", view=v, added_tickets=k, added_wrong=w,
                            incremental_error=w / k if k else np.nan, ci_low=lo, ci_high=hi))
    pd.DataFrame(inc).round(4).to_csv(rep / "incremental_tickets_by_step.csv", index=False)
    cum = []
    for t in THRESHOLDS[1:]:
        add = (conf >= t) & (conf < 0.78)
        k, w = int(add.sum()), int((~ok[add]).sum())
        lo, hi = wilson_interval(w, k)
        cum.append(dict(threshold=t, extra_vs_078=k, extra_wrong=w, incremental_error=w / k if k else np.nan, ci_low=lo, ci_high=hi,
                        share_from_new=int((add & masks["<0.50"]).sum()) / k if k else np.nan))
    pd.DataFrame(cum).round(4).to_csv(rep / "incremental_vs_078.csv", index=False)

    # ---- Part C: business simulation (overall validation) -------------------------------------------------------------
    ov = tab[tab["view"] == "all"].set_index("threshold")
    b_rows = []
    for t in THRESHOLDS:
        cov, err = ov.loc[t, "coverage"], ov.loc[t, "routing_error"]
        for vol in VOLUMES:
            auto, wrong = vol * cov, vol * cov * err
            hours_released = auto * MINUTES_PER_TICKET / 60
            b_rows.append(dict(threshold=t, tickets_per_month=vol, auto_routed=auto, human_review=vol - auto, expected_wrong_routes=wrong,
                               expected_correct_routes=auto - wrong, hours_released=hours_released, fte_equivalent=hours_released / HOURS_PER_FTE_MONTH,
                               gross_labor_value_saved=auto * COST_PER_TICKET, wrong_routing_cost=wrong * COST_PER_WRONG,
                               operating_cost=OPERATING_COST,
                               net_monthly_benefit_A=net_benefit(cov, err, vol), net_annual_benefit_A=12 * net_benefit(cov, err, vol),
                               net_monthly_benefit_B=net_benefit(cov, err, vol, count_wrong_as_saved=False),
                               net_annual_benefit_B=12 * net_benefit(cov, err, vol, count_wrong_as_saved=False)))
    pd.DataFrame(b_rows).round(2).to_csv(rep / "business_simulation.csv", index=False)
    sens = [dict(threshold=t, wrong_cost=wc, tickets_per_month=vol,
                 net_monthly_A=net_benefit(ov.loc[t, "coverage"], ov.loc[t, "routing_error"], vol, wc),
                 net_monthly_B=net_benefit(ov.loc[t, "coverage"], ov.loc[t, "routing_error"], vol, wc, False))
            for t in THRESHOLDS for wc in WRONG_COST_SENSITIVITY for vol in (10_000, 50_000)]
    pd.DataFrame(sens).round(2).to_csv(rep / "wrong_cost_sensitivity.csv", index=False)
    be_a, be_b = COST_PER_TICKET / COST_PER_WRONG, COST_PER_TICKET / (COST_PER_TICKET + COST_PER_WRONG)

    # mix sensitivity: what if the company's tickets are mostly NEW (no close partner in train)?
    sl = tab[tab["view"] != "all"].set_index(["view", "threshold"])
    mixes = {"validation mix (43/26/30)": [masks[r].mean() for r, _, _ in RANGES], "all new tickets (100/0/0)": [1, 0, 0],
             "mostly new (70/15/15)": [.70, .15, .15], "mostly familiar (20/30/50)": [.20, .30, .50]}
    mix_rows = []
    for mname, w in mixes.items():
        for t in THRESHOLDS:
            cov_s = np.array([sl.loc[(r, t), "coverage"] for r, _, _ in RANGES])
            err_s = np.array([sl.loc[(r, t), "routing_error"] for r, _, _ in RANGES])
            err_s = np.nan_to_num(err_s)
            cov = float((np.array(w) * cov_s).sum())
            wrong_rate = float((np.array(w) * cov_s * err_s).sum())          # wrong auto-routes per ticket
            err = wrong_rate / cov if cov else np.nan
            mix_rows.append(dict(mix=mname, threshold=t, coverage=cov, routing_error=err, wrong_per_1000=wrong_rate * 1000,
                                 net_monthly_10k_A=net_benefit(cov, err, 10_000) if cov else -OPERATING_COST,
                                 net_monthly_50k_A=net_benefit(cov, err, 50_000) if cov else -OPERATING_COST))
    pd.DataFrame(mix_rows).round(4).to_csv(rep / "mix_sensitivity.csv", index=False)

    # ---- statistical uncertainty: bootstrap of validation tickets ----------------------------------------------------
    rng = np.random.default_rng(42)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=args.bootstrap).astype(float)
    bs = []
    for t in THRESHOLDS:
        a = (conf >= t).astype(float); wr = ((conf >= t) & ~ok).astype(float)
        auto_b, wrong_b = W @ a, W @ wr
        cov_b, err_b = auto_b / n, np.where(auto_b > 0, wrong_b / np.maximum(auto_b, 1), np.nan)
        for vol in (10_000, 50_000):
            nb = np.array([net_benefit(c_, e_, vol) for c_, e_ in zip(cov_b, np.nan_to_num(err_b))])
            bs.append(dict(threshold=t, tickets_per_month=vol, coverage_lo=np.quantile(cov_b, .025), coverage_hi=np.quantile(cov_b, .975),
                           error_lo=np.nanquantile(err_b, .025), error_hi=np.nanquantile(err_b, .975),
                           net_monthly_A_lo=np.quantile(nb, .025), net_monthly_A_hi=np.quantile(nb, .975), prob_net_positive=float((nb > 0).mean())))
    pd.DataFrame(bs).round(4).to_csv(rep / "bootstrap_uncertainty.csv", index=False)

    # ---- plots ---------------------------------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r for r, _, _ in RANGES]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, r in zip(axes, names):
        ax.hist(conf[masks[r]], bins=np.linspace(0, 1, 21), color="#4C72B0"); ax.axvline(0.78, color="red", ls="--", lw=1)
        ax.set_title(f"similarity {r} (n={int(masks[r].sum())})", fontsize=10); ax.set_xlabel("confidence")
    axes[0].set_ylabel("tickets"); fig.tight_layout(); fig.savefig(rep / "confidence_histogram_by_range.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot([conf[masks[r]] for r in names], showfliers=True); ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names); ax.axhline(0.78, color="red", ls="--", lw=1)
    ax.set_xlabel("max cosine similarity to train"); ax.set_ylabel("confidence"); ax.set_title("Confidence by similarity range (validation)", fontsize=10)
    fig.tight_layout(); fig.savefig(rep / "confidence_boxplot_by_range.png", dpi=140); plt.close(fig)
    sm = pd.DataFrame(rows).set_index("range").loc[["all"] + names]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(sm.index, sm["accuracy"], yerr=[sm["accuracy"] - sm["accuracy_ci_low"], sm["accuracy_ci_high"] - sm["accuracy"]], color="#55A868", capsize=4)
    for i, v in enumerate(sm["accuracy"]): ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.1); ax.set_ylabel("accuracy"); ax.set_title("Accuracy by similarity range (validation, 95% Wilson)", fontsize=10)
    fig.tight_layout(); fig.savefig(rep / "accuracy_by_similarity_range.png", dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for v, m in masks.items():
        axes[0].plot(THRESHOLDS, [metrics(conf[m], ok[m], t)["coverage"] for t in THRESHOLDS], "o-", label=v)
        axes[1].plot(THRESHOLDS, [metrics(conf[m], ok[m], t)["routing_error"] for t in THRESHOLDS], "o-", label=v)
    axes[0].set_title("Auto coverage vs threshold"); axes[1].set_title("Routing error vs threshold"); axes[1].axhline(0.05, color="red", ls="--", lw=1)
    for ax in axes: ax.set_xlabel("threshold"); ax.invert_xaxis(); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(rep / "coverage_and_error_vs_threshold.png", dpi=140); plt.close(fig)
    b10 = pd.DataFrame(bs); b10 = b10[b10["tickets_per_month"] == 50_000]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(b10["threshold"], [net_benefit(ov.loc[t, "coverage"], ov.loc[t, "routing_error"], 50_000) for t in b10["threshold"]], "o-", label="net monthly benefit (A)")
    ax.fill_between(b10["threshold"], b10["net_monthly_A_lo"], b10["net_monthly_A_hi"], alpha=0.25, label="95% bootstrap interval")
    ax.invert_xaxis(); ax.set_xlabel("threshold"); ax.set_ylabel("USD per month (50,000 tickets/month, assumptions)"); ax.legend(); ax.set_title("Net monthly benefit vs threshold", fontsize=10)
    fig.tight_layout(); fig.savefig(rep / "net_benefit_vs_threshold_50k.png", dpi=140); plt.close(fig)

    (rep / "summary.json").write_text(json.dumps(dict(
        n_validation=n, model=meta["run"], calibration=meta["calibration_method"], overall_accuracy=float(ok.mean()),
        assumptions=dict(minutes_per_ticket=MINUTES_PER_TICKET, hourly_cost=HOURLY_COST, cost_per_wrong_route=COST_PER_WRONG, operating_cost=OPERATING_COST,
                         manual_cost_per_ticket=COST_PER_TICKET, break_even_error_A=be_a, break_even_error_B=be_b),
        reproduction_at_078=dict(all=chk, realistic=chk_r)), indent=2, default=float))
    print("done ->", rep)


if __name__ == "__main__":
    main()
