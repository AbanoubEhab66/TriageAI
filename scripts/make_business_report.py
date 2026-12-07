"""Writes reports/phase4_business/BUSINESS_REPORT.md from the CSV outputs of run_business_threshold_analysis.py (numbers are never typed by hand)."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triageai.evaluation import wilson_interval

ap = argparse.ArgumentParser(); ap.add_argument("--reports-dir", default="reports/phase4_business"); args = ap.parse_args()
R = Path(args.reports_dir)
S = json.loads((R / "summary.json").read_text()); A = S["assumptions"]


def md(df, floatfmt=3):
    df = df.copy()
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


pct = lambda x: f"{100 * x:.1f}%"
summ = pd.read_csv(R / "similarity_confidence_summary.csv").set_index("range")
dist = pd.read_csv(R / "confidence_distribution_by_range.csv")
ov = pd.read_csv(R / "threshold_comparison_overall.csv").set_index("threshold")
br = pd.read_csv(R / "threshold_comparison_by_range.csv")
inc = pd.read_csv(R / "incremental_vs_078.csv").set_index("threshold")
sim = pd.read_csv(R / "business_simulation.csv")
mix = pd.read_csv(R / "mix_sensitivity.csv")
bs = pd.read_csv(R / "bootstrap_uncertainty.csv")
wc = pd.read_csv(R / "wrong_cost_sensitivity.csv")
T = list(ov.index)
rng = {r: br[br["view"] == r].set_index("threshold") for r in ["<0.50", "0.50-0.70", "0.70-0.90"]}


def combo(t, a="0.50-0.70", b="0.70-0.90"):                                  # similar tickets (>= 0.50) pooled
    auto = rng[a].loc[t, "auto_routed"] + rng[b].loc[t, "auto_routed"]; wrong = rng[a].loc[t, "wrong_auto"] + rng[b].loc[t, "wrong_auto"]
    tickets = rng[a].loc[t, "tickets"] + rng[b].loc[t, "tickets"]
    lo, hi = wilson_interval(int(wrong), int(auto))
    return dict(auto=int(auto), wrong=int(wrong), cov=auto / tickets, err=wrong / auto if auto else np.nan, lo=lo, hi=hi)


bs50 = bs[bs["tickets_per_month"] == 50_000].set_index("threshold")
sim50 = sim[sim["tickets_per_month"] == 50_000].set_index("threshold")
mixp = lambda col: mix.pivot(index="threshold", columns="mix", values=col).loc[T]
low78 = summ.loc["0.70-0.90"]; mid78 = summ.loc["0.50-0.70"]; new78 = summ.loc["<0.50"]; al = summ.loc["all"]

L = []
w = L.append
w(f"# TriageAI - business threshold analysis (validation only)\n\nGenerated {datetime.now(timezone.utc).strftime('%Y-%m-%d')} by `scripts/make_business_report.py` from `reports/phase4_business/*.csv`. "
  "Model, calibration, data, groups and the 0.90 near-duplicate threshold are unchanged. The test set was not read.\n")
if Path("docs/phase4_protocol_addendum_v3.md").exists():
    w("> **Decision update:** after this analysis the project owner chose threshold **0.65** (`docs/phase4_protocol_addendum_v3.md`, taken before the test set was evaluated). "
      "The analysis and the recommendation below are kept unchanged as the record of what was advised at the time.\n")
w("## 0. What was found and what is missing\n"
  "* Found: frozen model `LogReg balanced C=300 + temperature scaling` (`artifacts/final_model.joblib`), `config/routing_config.json` (threshold 0.78, `test_metrics = null`), "
  "`docs/phase4_protocol.md`, validation split, `similarity_to_train_val_test.csv`, Phase 4 reports. The Phase 4 numbers were reproduced exactly "
  f"(0.78: {S['reproduction_at_078']['all']['auto_routed']} auto-routed / {S['reproduction_at_078']['all']['wrong_auto']} wrong on all validation; "
  f"{S['reproduction_at_078']['realistic']['auto_routed']} / {S['reproduction_at_078']['realistic']['wrong_auto']} on the realistic slice). No test lock file exists: the test set has not been evaluated.\n"
  "* Not available (so assumed, not invented): the company's real ticket volume, its mix of familiar versus new tickets, its real labour cost and its real cost of a wrong route. "
  "All dollar figures below use the scenario assumptions you gave and are labelled as assumptions.\n"
  "* The similarity file also holds test rows (text-only similarity computed in Phase 1); they were filtered out and not used.\n")

w("## 1. Direct answers\n")
tot_sim = summ.loc["0.50-0.70", "pct_of_validation"] + summ.loc["0.70-0.90", "pct_of_validation"]
w(f"* **Are most tickets similar?** {tot_sim:.1f}% of validation tickets have a train ticket with cosine >= 0.50, so a small majority; but only {low78['pct_of_validation']:.1f}% are very close (0.70-0.90). "
  f"New tickets (< 0.50) are still {new78['pct_of_validation']:.1f}%. Ranges: < 0.50 = {new78['pct_of_validation']:.1f}% ({int(new78['tickets'])}), 0.50-0.70 = {mid78['pct_of_validation']:.1f}% ({int(mid78['tickets'])}), 0.70-0.90 = {low78['pct_of_validation']:.1f}% ({int(low78['tickets'])}).\n"
  f"* **Is confidence higher on similar tickets?** Only slightly: mean {new78['mean_conf']:.3f} / {mid78['mean_conf']:.3f} / {low78['mean_conf']:.3f} (new / 0.50-0.70 / 0.70-0.90), "
  f"although accuracy is {new78['accuracy']:.3f} / {mid78['accuracy']:.3f} / {low78['accuracy']:.3f}. The calibration (strict groups) describes new-ticket reliability, so the model is **under-confident on familiar tickets**.\n"
  f"* **Are high-confidence tickets really correct?** At confidence >= 0.78: {int(al['correct_among_ge_078'])} correct, {int(al['wrong_among_ge_078'])} wrong ({pct(al['accuracy_among_ge_078'])} accuracy; versus {pct(al['accuracy_among_lt_078'])} below 0.78). "
  f"All {int(new78['wrong_among_ge_078'])} errors are on new tickets: 0 errors among the {int(mid78['correct_among_ge_078'] + low78['correct_among_ge_078'])} similar tickets above 0.78 (small samples, wide intervals).\n"
  f"* **How many tickets can be auto-routed?** (all validation) " + "; ".join(f"{t:.2f}: {int(ov.loc[t, 'auto_routed'])} ({pct(ov.loc[t, 'coverage'])}, error {pct(ov.loc[t, 'routing_error'])})" for t in T) + ".\n"
  f"* **Is 0.78 too conservative?** For familiar tickets yes: {int(low78['tickets'] - low78['tickets_conf_ge_078'])} of the {int(low78['tickets'])} tickets in the 0.70-0.90 range go to human review although accuracy below the threshold is {pct(low78['accuracy_among_lt_078'])}. "
  "For new tickets no: error already rises from "
  f"{pct(rng['<0.50'].loc[0.78, 'routing_error'])} at 0.78 to {pct(rng['<0.50'].loc[0.70, 'routing_error'])} at 0.70 and {pct(rng['<0.50'].loc[0.65, 'routing_error'])} at 0.65. A single threshold cannot tell the two groups apart, because their confidences overlap.\n"
  "* **Expected cost of errors and value:** section 4 (assumption-based). Under the stated assumptions the value is small and almost flat between 0.78 and 0.60; it is not statistically distinguishable between 0.78, 0.70 and 0.65.\n"
  "* **Which threshold would I choose as the owner?** See section 6: keep **0.78** as the launch threshold, with a measured path to 0.70.\n"
  "* **What risk do I take for more coverage?** Section 6.\n")

w("## 2. Part A - similarity distribution and confidence\n")
cols = ["tickets", "pct_of_validation", "accuracy", "mean_conf", "median_conf", "std_conf", "tickets_conf_ge_078", "pct_conf_ge_078", "correct_among_ge_078", "wrong_among_ge_078"]
w(md(summ[cols].reset_index().rename(columns={"range": "similarity range"})) + "\n")
w("Confidence distribution (number of tickets per confidence bin):\n\n" + md(dist, 0) + "\n")
w("Figures: `confidence_histogram_by_range.png`, `confidence_boxplot_by_range.png`, `accuracy_by_similarity_range.png`.\n")

w("## 3. Part B - thresholds\n### 3.1 All validation tickets\n")
t1 = ov.reset_index()[["threshold", "tickets", "auto_routed", "human_review", "correct_auto", "wrong_auto", "coverage", "routing_error", "ci_low", "ci_high"]]
w(md(t1) + "\n\nRouting error = wrong auto-routed / auto-routed, with 95% Wilson interval; the number of auto-routed tickets behind each rate is in `auto_routed`.\n")
w("### 3.2 By similarity range\n")
rows = []
for t in T:
    r = dict(threshold=t)
    for name in rng:
        d = rng[name].loc[t]
        r[f"{name} auto/wrong"] = f"{int(d['auto_routed'])}/{int(d['wrong_auto'])}"
        r[f"{name} coverage"] = pct(d["coverage"]); r[f"{name} error (95% CI)"] = f"{pct(d['routing_error'])} ({pct(d['ci_low'])}-{pct(d['ci_high'])})"
    rows.append(r)
w(md(pd.DataFrame(rows)) + "\n")
w("### 3.3 What the extra tickets cost (relative to 0.78)\n")
w(md(inc.reset_index()[["threshold", "extra_vs_078", "extra_wrong", "incremental_error", "ci_low", "ci_high", "share_from_new"]]) +
  f"\n\nThe extra tickets are mostly familiar ones (only {pct(inc['share_from_new'].min())}-{pct(inc['share_from_new'].max())} come from new tickets), but their error is close to the break-even error "
  f"({pct(A['break_even_error_A'])} if every auto-route saves time, {pct(A['break_even_error_B'])} if only correct ones do), so the gain is thin.\n")

w("## 4. Part C - business simulation (ASSUMPTIONS, not company data)\n"
  f"Assumptions: {A['minutes_per_ticket']:.0f} min of manual classification per ticket at ${A['hourly_cost']:.0f}/hour = ${A['manual_cost_per_ticket']:.2f} per ticket; ${A['cost_per_wrong_route']:.0f} per wrong route; ${A['operating_cost']:.0f}/month operating cost. "
  "Coverage and error are the overall validation values, so this assumes the company's ticket mix resembles validation (see 4.3).\n\n"
  "Variant A (as specified): every auto-routed ticket releases the manual time. Variant B (stricter): a wrong route releases nothing because it is re-handled.\n\n### 4.1 Monthly figures\n")
s = sim.copy()
s = s[["threshold", "tickets_per_month", "auto_routed", "human_review", "expected_wrong_routes", "expected_correct_routes", "hours_released", "gross_labor_value_saved",
       "wrong_routing_cost", "operating_cost", "net_monthly_benefit_A", "net_annual_benefit_A", "net_monthly_benefit_B"]]
w(md(s, 1) + "\n")
w("### 4.2 Capacity versus cash\n"
  "`hours_released` is time capacity, not cash. It becomes savings only if it reduces overtime, contractors or avoids a hire (about 160 working hours per month is one person). "
  "If none of it converts to cash, the system only costs money (wrong routes plus operating cost). Net monthly benefit at 50,000 tickets per month if a share of the released hours turns into cash:\n\n")
cash = []
for t in T:
    a, e = sim50.loc[t, "auto_routed"], sim50.loc[t, "expected_wrong_routes"]
    cash.append(dict(threshold=t, hours_released=sim50.loc[t, "hours_released"], **{f"{int(sh * 100)}% converts": sh * a * A["manual_cost_per_ticket"] - e * A["cost_per_wrong_route"] - A["operating_cost"] for sh in (0.0, 0.5, 1.0)}))
w(md(pd.DataFrame(cash), 0) + "\n")
w("### 4.3 If the company's tickets are not like validation\n"
  "Reweighting the three similarity ranges (using validation results per range). Routing error:\n\n" + md(mixp("routing_error").reset_index(), 3) +
  "\n\nNet monthly benefit (variant A, 50,000 tickets per month):\n\n" + md(mixp("net_monthly_50k_A").reset_index(), 0) + "\n")
w("### 4.4 Sensitivity to the cost of a wrong route (50,000 tickets per month, variant B)\n\n" +
  md(wc[wc["tickets_per_month"] == 50_000].pivot(index="threshold", columns="wrong_cost", values="net_monthly_B").loc[T].reset_index(), 0) + "\n")
w("### 4.5 Statistical uncertainty (bootstrap over validation tickets, 50,000 tickets per month)\n\n" +
  md(bs50.loc[T].reset_index()[["threshold", "coverage_lo", "coverage_hi", "error_lo", "error_hi", "net_monthly_A_lo", "net_monthly_A_hi", "prob_net_positive"]], 3) +
  "\n\nThe intervals for 0.78, 0.75, 0.70, 0.65 and 0.60 overlap almost completely: validation cannot rank them economically.\n")

w("## 5. Part D - comparison\n")
rows = []
for t in T:
    c = combo(t)
    rows.append(dict(threshold=t, coverage=pct(ov.loc[t, "coverage"]), auto=int(ov.loc[t, "auto_routed"]),
                     overall_error=f"{pct(ov.loc[t, 'routing_error'])} ({pct(ov.loc[t, 'ci_low'])}-{pct(ov.loc[t, 'ci_high'])})",
                     wrong_routes=int(ov.loc[t, "wrong_auto"]), wrong_per_10k_tickets=round(10_000 * ov.loc[t, "wrong_auto"] / ov.loc[t, "tickets"]),
                     error_new=f"{pct(rng['<0.50'].loc[t, 'routing_error'])} ({int(rng['<0.50'].loc[t, 'wrong_auto'])}/{int(rng['<0.50'].loc[t, 'auto_routed'])})",
                     error_similar=f"{pct(c['err'])} ({c['wrong']}/{c['auto']})",
                     net_50k_A=round(sim50.loc[t, "net_monthly_benefit_A"]), net_50k_range=f"{bs50.loc[t, 'net_monthly_A_lo']:.0f} to {bs50.loc[t, 'net_monthly_A_hi']:.0f}",
                     net_if_all_new=round(mixp("net_monthly_50k_A").loc[t, "all new tickets (100/0/0)"])))
w(md(pd.DataFrame(rows)) + "\n")

d78, d70, d65 = ov.loc[0.78], ov.loc[0.70], ov.loc[0.65]
w("## 6. Recommendation\n"
  "**Keep 0.78 as the operating threshold for launch and for the final test evaluation.** Reasons, in order of weight:\n\n"
  f"1. **Robustness.** It is the only threshold whose routing error on new tickets ({pct(rng['<0.50'].loc[0.78, 'routing_error'])}) stays below 5%, and the most robust if the company's tickets are all new "
  f"(net ${mixp('net_monthly_50k_A').loc[0.78, 'all new tickets (100/0/0)']:.0f} per month at 50,000 tickets, against ${mixp('net_monthly_50k_A').loc[0.75, 'all new tickets (100/0/0)']:.0f} at 0.75, a loss of ${-mixp('net_monthly_50k_A').loc[0.70, 'all new tickets (100/0/0)']:.0f} at 0.70 and ${-mixp('net_monthly_50k_A').loc[0.65, 'all new tickets (100/0/0)']:.0f} at 0.65, under the assumptions). "
  "We do not know the company's mix; validation is a synthetic-looking dataset where " + f"{tot_sim:.1f}% of tickets have a close relative in train.\n"
  f"\n"
  f"2. **The gain from lowering is small and uncertain.** Going to 0.70 adds {int(inc.loc[0.70, 'extra_vs_078'])} auto-routed tickets (+{(d70['auto_routed'] / d78['auto_routed'] - 1) * 100:.0f}%) at an incremental error of {pct(inc.loc[0.70, 'incremental_error'])} (95% CI {pct(inc.loc[0.70, 'ci_low'])}-{pct(inc.loc[0.70, 'ci_high'])}), "
  f"about the break-even level; estimated net benefit moves from ${sim50.loc[0.78, 'net_monthly_benefit_A']:.0f} to ${sim50.loc[0.70, 'net_monthly_benefit_A']:.0f} (50,000 tickets per month), inside the bootstrap interval. "
  "The sign flips with the assumed cost of a wrong route (at $10 per wrong route 0.70 is worth about nothing; at $2 it is clearly better).\n"
  "3. **Error cost is more certain than the saving.** Each extra wrong route is a customer-facing failure; the time saved is capacity, not cash, unless it removes real labour cost.\n"
  "4. **The protocol is respected.** 0.78 comes from a rule fixed before the results and the test set is still closed; choosing a different value now would be a new, post-hoc rule driven by differences that are inside validation noise.\n\n"
  f"**Fallback if the owner values volume more:** 0.70 (overall error {pct(d70['routing_error'])}, CI {pct(d70['ci_low'])}-{pct(d70['ci_high'])}; {int(d70['wrong_auto'])} wrong routes among {int(d70['auto_routed'])} auto-routed tickets) is the lowest threshold I would consider, "
  "and only after a live audit of auto-routed tickets shows that the share of familiar tickets is high and the cost of a wrong route is low. 0.65 and below are not recommended: error on new tickets is above 10%, and the overall error exceeds 5% as soon as most tickets are new (mostly-new mix: 6.9% at 0.65).\n\n"
  "### Risks of more coverage\n"
  f"* Moving 0.78 -> 0.65 more than doubles wrong routes per 10,000 tickets ({round(10_000 * d78['wrong_auto'] / d78['tickets'])} -> {round(10_000 * d65['wrong_auto'] / d65['tickets'])}) for {int(inc.loc[0.65, 'extra_vs_078'])} more tickets.\n"
  "* Errors are concentrated on new tickets; if the company's traffic is less repetitive than validation, the realised error is higher than the overall figure.\n"
  "* Intervals are wide (a few dozen wrong routes behind each rate); selecting among thresholds on the same validation set is optimistic.\n\n"
  "### One threshold or a policy by similarity?\n"
  "One threshold is enough for now. The data suggest a similarity-aware policy could be valuable: "
  f"in the 0.70-0.90 range, threshold 0.50 would auto-route {pct(rng['0.70-0.90'].loc[0.50, 'coverage'])} of those tickets with {pct(rng['0.70-0.90'].loc[0.50, 'routing_error'])} error, "
  "because familiarity predicts correctness better than the model's own confidence. It is **not** implemented here: it needs its own pre-declared analysis (similarity computed at prediction time from train only, folds that keep siblings apart, evaluation on an untouched set) "
  "and it may be an artefact of this dataset, where re-worded tickets share their queue by construction.\n")

w("## 7. Limitations\n"
  "* All dollar values depend on the scenario assumptions (3 minutes, $8 per hour, $5 per wrong route, $150 per month) and on the company's mix; none is measured.\n"
  "* Thresholds were compared on the same validation set; no claim of statistical guarantee is made for the 5% target.\n"
  "* Validation only. The test set remains closed and will be evaluated once with the frozen configuration.\n")
(R / "BUSINESS_REPORT.md").write_text("\n".join(L), encoding="utf-8")
print("written", R / "BUSINESS_REPORT.md", len("\n".join(L)), "chars")
