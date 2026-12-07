# Phase 4 protocol - addendum v4 (robust model v2 and threshold 0.69)

This addendum does not edit `phase4_protocol.md`, addendum v2 or v3; they stay as the record. It was written **before the test set was evaluated**; the test set was not read by any v2 code or experiment.

## Why v1 was replaced
Hand testing the v1 app showed three problems, all reproduced on validation (`reports/phase5_robust/v1_vs_v2_validation.csv`):
1. **Short tickets.** v1 was trained only on long, formal e-mails. A subject plus one sentence, the way a person types a ticket, gave 50-52% accuracy (68.8% on full tickets).
2. **Too much REVIEW.** v1 used the softmax maximum as confidence. It separates right from wrong answers poorly (AUC 0.78), so 85% of validation tickets went to REVIEW at 0.65.
3. **Weak suggestions.** Top-2 contained the true department only 81% of the time; reviewers saw two names.

## What changed (`src/triageai/robust.py`, `scripts/build_robust_model.py`)
* **Augmentation of the training split only:** each training ticket is also used as subject only, first sentence, and random 1-2 sentence variants, greeting/sign-off removed. Same label, no new data invented, validation/test untouched.
* **One model:** LinearSVC (balanced) on word 1-3-gram TF-IDF.
* **Learned confidence:** gradient boosting (depth 3) predicts "this prediction is correct" from out-of-fold predictions on TRAIN (5 group-aware folds on `group_id`, the same grouping that built the splits). Inputs: top score, margin, softmax maximum, cosine to the closest train tickets, kNN agreement, text length.
* **Router/app:** AUTO/REVIEW uses that confidence; the three most plausible departments are shown, ordered by the SVC scores.
* Choices made while looking at validation (disclosed): the kNN confidence features, gradient boosting instead of logistic regression for the confidence, and SVC C. The test set played no part.

## Threshold rule (v4)
Lowest threshold on a 0.005 grid such that, on validation, **overall routing error <= 5% and realistic-slice routing error <= 10%**, with at least 30 auto-routed tickets in each view. v3's 0.65 had a realistic-slice error of 10.7%; v4 keeps that slice as a binding condition instead of a disclosure. Result: **0.69**.

## Validation results (threshold 0.69)
| View | Tickets | AUTO | AUTO errors | Coverage | Routing error (95% Wilson) |
|---|---|---|---|---|---|
| All | 2450 | 1397 | 29 | 57.0% | 2.1% (1.4%-3.0%) |
| Realistic (new scenarios, cosine < 0.50) | 1064 | 154 | 15 | 14.5% | 9.7% (6.0%-15.4%) |
| Similar to train (>= 0.50) | 1386 | 1243 | 14 | 89.7% | 1.1% (0.7%-1.9%) |

For comparison v1 at 0.65: coverage 15.3%, error 4.3% (all); coverage 11.5%, error 10.7% (realistic).

Classification quality on full validation tickets: accuracy 69.1% (v1 68.8%), macro-F1 0.691 (v1 0.705), top-3 86.3% (v1 top-3 88.1%). Short inputs: subject + first sentence 62.2% (v1 52.3%), first sentence only 58.9% (v1 50.3%), subject only 45.0% (v1 40.2%).

## Honest limits
* On genuinely new scenarios accuracy is still about 42% (v1 44%): this is the label-noise ceiling described in `data_limitations.md` (Technical, Product, Customer Service and IT Support share the same topics; small departments like Human Resources and General Inquiry contain tickets that are not about their department). More modelling does not fix labels that the text does not determine.
* High coverage comes from recognising re-worded versions of known scenarios. A ticket unlike anything in train gets a low confidence and goes to REVIEW; that is intended.
* The threshold and the confidence model were chosen on validation, so the validation numbers above are optimistic; expect the test error to be somewhat higher. The test set is still unread and `run_final_test.py --confirm-freeze` has not been run.
