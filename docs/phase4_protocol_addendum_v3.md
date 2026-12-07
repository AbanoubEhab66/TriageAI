# Phase 4 protocol - addendum v3 (decision to use threshold 0.65)

This addendum does not edit `docs/phase4_protocol.md` or addendum v2; both stay as the record. It records a **post-hoc decision by the project owner, taken before the test set was evaluated**.

## Decision
Operating threshold: **0.65** (previously 0.78). Model, calibration, data, groups and the 0.90 near-duplicate threshold are unchanged. The test set was not read.

## Why
* The owner works on the whole ticket stream, so the primary evaluation view is **all validation tickets**. The realistic slice (`max_cosine_to_train < 0.50`) stays in every report as a secondary disclosure; it no longer drives the decision.
* Rule applied to the primary view (the original plan wording: highest coverage with routing error <= 5% on validation): on all validation tickets with a 0.01 grid the rule gives **0.64**
  (error 4.7%, 95% Wilson interval 3.1%-7.3%). The owner chose **0.65**, one step more conservative, to keep a margin from the 5% boundary.
* Business reason: more tickets are routed automatically (coverage 15.3% against 8.1% at 0.78). Under the scenario assumptions of addendum v2 the estimated net benefit is the highest of the tested thresholds,
  but the difference to 0.78 and 0.70 is inside the bootstrap uncertainty.

## What this costs (validation)
See `reports/phase4_threshold_065/routing_at_selected_threshold.csv` and `BUSINESS_REPORT.md`.
* All tickets: 376 auto-routed, error about 4.3% (interval 2.6%-6.8%). Against 0.78 this is 177 more auto-routed tickets with an incremental error of about 6.8%, and wrong routes per 10,000 tickets go from about 16 to about 65.
* The 5% target holds for all tickets on validation but **not for new tickets** (no close partner in train): error about 10.7% (13 wrong among 122 auto-routed). If the company's tickets are mostly new, the real error will be higher than the overall figure.
* The upper end of the interval (6.8%) is above 5%: the target is observed on validation, not guaranteed.
* The threshold was chosen on the same validation set it is reported on, so the figures are optimistic.

## Rules from now on
* The threshold is frozen at 0.65. It is not changed after the test set is evaluated, whatever the result (if routing error exceeds 5% on test it is reported as it is).
* Every report shows all tickets first, then the two secondary views (new tickets and similar tickets), with counts and 95% Wilson intervals. Dollar figures are labelled as scenario assumptions.
* `run_final_test.py --confirm-freeze` is run once after this decision.
