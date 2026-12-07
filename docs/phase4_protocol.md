# Phase 4 protocol - fixed BEFORE any calibration or routing result was looked at

Date: 2 December 2026. Owner: Abanoub Ehab. Applies to calibration, threshold selection, routing and the final test.

## Data
* Shared split, near-duplicate threshold 0.90 (files and hashes in `RESET_INSTRUCTIONS.md`). `random_state = 42` everywhere.
* Two views of every validation / test number, always reported together:
  **all tickets** and the **realistic slice** (`max_cosine_to_train < 0.50`, from `similarity_to_train_val_test.csv`).
* Test set: read once, after everything below is frozen (`run_final_test.py`, guarded by a lock file).

## Candidates
The 5 Phase 3 candidates in `artifacts/candidates.json` (4 official + 1 alternate). No new model families.

## Calibration (train only)
* Methods: **sigmoid**, **isotonic** (`CalibratedClassifierCV` on the WHOLE pipeline, `ensemble=False`, ready-made group-aware splits)
  and **temperature scaling** (one parameter fitted on out-of-fold scores). Raw probabilities are reported for comparison only.
* Folds: 5-fold `StratifiedGroupKFold(shuffle=True, random_state=42)` with **strict groups** = tickets of train linked at cosine >= 0.50
  (text only). Reason: with the 0.90 split, sibling tickets (cosine 0.50-0.90) would otherwise sit on both sides of a calibration fold and make
  out-of-fold predictions look more reliable than they are on new tickets.
* The final artifact is the calibrated model (fitted on train only). Validation and test are never used to fit a calibrator.
* Calibration is not assumed to help: raw vs calibrated ECE is reported for every candidate. Isotonic is not adopted automatically.

## Metrics (one definition, `triageai.evaluation`)
* Confidence = max class probability. AUTO if `confidence >= threshold` (equal to the threshold is AUTO).
* Coverage = auto / all. Routing Error = wrong auto / auto. Human Review Rate = 1 - Coverage. 95% Wilson interval on the routing error,
  with counts (auto-routed, errors).
* ECE: 15 equal-width bins on top-label confidence (same code for raw and calibrated). Also MCE, multiclass Brier score, accuracy, macro-F1, top-2.
* Reliability diagrams (10 bins) for raw and calibrated.

## Selection rules
1. **Threshold** (per candidate and method): grid 0.30-1.00 step 0.01; the LOWEST threshold whose routing error on the
   **realistic slice of validation** is <= 5% with at least **30** auto-routed tickets. If none qualifies, report "target not achieved" with the
   closest result; the 5% target is never changed.
2. **Candidate + method**: only calibrated methods are eligible. Primary criterion = coverage reached under rule 1.
   Candidates within 2 coverage points of the best are tied; among ties choose the lowest ECE on the realistic slice, then the highest macro-F1.
3. The chosen threshold is global. Per-class thresholds are not used (too few auto-routed tickets per class); per-class routing metrics are reported.
4. After selection nothing is changed. The config stores `validation_metrics`; `test_metrics` stays empty until the single test run.

## Reporting rules
* Report the overall number and the realistic slice side by side; routing error with its interval and the number of tickets behind it.
* If the error target is not met (on validation or on test) the result is shown as it is.
* Small classes (General Inquiry, Human Resources, Sales) have few validation tickets: their per-class numbers carry wide intervals and a warning.
* No tickets are relabelled or removed. Error analysis on test is allowed only after the final numbers are written, and changes nothing.

## Out of scope
Per-class thresholds, new model families, sentence embeddings, relabelling, oversampling.
