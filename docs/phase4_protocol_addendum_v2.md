# Phase 4 protocol - addendum v2 (business review of the threshold)

Date: 2026-12-05. This addendum **does not replace** `docs/phase4_protocol.md`; the original protocol stays in force and was not edited.

## Why the decision was reviewed
An external review asked, from a business-owner point of view, whether choosing the threshold on the realistic slice alone is more conservative than necessary
(it may block familiar tickets that could be routed safely). The original rule (threshold on the realistic slice, <= 5% routing error, at least 30 auto-routed tickets)
was fixed before any result was seen; this review is a new, post-hoc analysis and is recorded as such.

## What was kept fixed (checked, not assumed)
* Model `LogReg_balanced__uni_bi__C300` + `temperature`; `artifacts/final_model.joblib` sha256[:12] = `cb3195b11b66`.
* `config/routing_config.json` unchanged by this review: threshold 0.78, sha256[:12] = `9f2bfb443763`, `test_metrics` = None.
* Data, groups and the 0.90 near-duplicate threshold unchanged; nothing retrained, recalibrated or removed.
* **The test set was not read** (`scripts/run_business_threshold_analysis.py` loads train.csv and val.csv only; test rows of the similarity file are filtered out). No test lock file exists.

## Additional analyses (validation only)
`scripts/run_business_threshold_analysis.py` -> `reports/phase4_business/`; report: `BUSINESS_REPORT.md`; notebook: `notebooks/05_business_threshold_analysis.ipynb`.
1. Similarity ranges (< 0.50, 0.50-0.70, 0.70-0.90): size, accuracy, confidence mean / median / std / distribution, tickets and errors at confidence >= 0.78.
2. Thresholds 0.78, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50 on all validation and on each range, with 95% Wilson intervals and the counts behind them; incremental error of the extra tickets.
3. Business simulation for 10k / 20k / 50k / 100k tickets per month with scenario assumptions (3 min per ticket, $8 per hour, $5 per wrong route, $150 per month), two accounting variants,
   time capacity versus cash, sensitivity to the cost of a wrong route, to the company's ticket mix, and a bootstrap over validation tickets.

## Result and decision
* The selection rule is **reviewed and retained**; no new rule is adopted. The operating threshold stays **0.78**.
* Findings that motivate keeping it: the 0.78-0.65 range is economically flat within bootstrap uncertainty; error on new tickets rises from 4.4% (0.78) to 8.7% (0.70) and 10.7% (0.65);
  the value of lower thresholds depends on assumptions (cost of a wrong route, share of familiar tickets) that are not known.
* 0.78 is conservative for familiar tickets (the model is under-confident there), but a single confidence threshold cannot separate them from new tickets.

## Conditions to change the threshold in the future
Only through a new, dated protocol written before looking at new results, based on evidence outside the data used to choose (a live audit of auto-routed tickets, or a held-out set), and never after the test set has been evaluated.
A similarity-aware policy (different thresholds by similarity to train) is **not** implemented: it needs its own protocol (similarity computed at prediction time from train only, folds that keep siblings apart, evaluation on untouched data)
and may be an artefact of this dataset.

## Reporting requirement added
Final results are reported for all tickets, new tickets (< 0.50) and similar tickets (>= 0.50), with intervals and counts. Dollar figures are always labelled as scenario assumptions, and released time is called capacity, not cash.

## Risks and limits
Thresholds were compared on the same validation set (optimistic selection); intervals are wide; the company's real ticket mix and costs are unknown.

## Update
Superseded for the operating threshold by `docs/phase4_protocol_addendum_v3.md` (owner decision: 0.65, before the test set was evaluated). The analysis above is unchanged.
