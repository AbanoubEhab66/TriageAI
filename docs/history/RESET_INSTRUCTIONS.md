# Reset to the 0.90 split - what everyone does (final delivery: 4 December)

## Decision
Supervisor decision: the near-duplicate threshold is **cosine >= 0.90**. Only tickets that are the same ticket re-worded are grouped.
Tickets that merely share a scenario are different tickets and may fall in different splits.
Everything that depended on the old 0.70 split is invalid and must be re-run on the new files.

## Rule for every report and slide (non-negotiable)
Show two numbers side by side: **overall** and **realistic slice** (validation/test tickets with `max_cosine_to_train < 0.50`,
file `similarity_to_train_val_test.csv`). On the new split, 30% of validation tickets have a train ticket with cosine 0.70-0.90
and are classified far better than tickets with no close partner; the overall number alone would overstate generalisation.

## New files (check the hashes, sha256 first 12 characters)
| File | Hash |
|---|---|
| `train.csv` | b074cc2b82cc |
| `val.csv` | 58b5587242d3 |
| `test.csv` | 241b9fef7153 |
| `prepared_dataset.csv` | 5290e6267dea |

Same 16,338 tickets, same `ticket_id` / `raw_row_id` / text; only `group_id` and the assignment to splits changed
(train 11,439 / val 2,450 / test 2,449 = 70.01 / 15.00 / 14.99 %, no group crosses a split). Files were produced by the Phase 1
notebook v2 with scikit-learn 1.9.1 (`split_provenance.json`). **Do not regenerate them**: fold assignment can differ between versions.

## Who does what
| Who | Do |
|---|---|
| **Everyone** | Delete the old `train/val/test.csv`; copy the new ones; verify the hashes. Do not open `test.csv`. Tag old MLflow runs `old_split` (do not compare them with new ones). |
| **Farah** | Push `phase1_outputs_v2` and `TriageAI_Phase1_Data_EDA_Split_v2.ipynb` in a Pull Request. Fill `reviewer_decision` for at least 50 pairs of `near_duplicate_review_samples.csv` (bands 0.80-0.99) to document the threshold. |
| **Ahmed Ashraf** | `python run_feature_experiments.py --data-dir data --reports-dir reports`. Expect: best = `tfidf_uni_bi_stopwords`, val macro-F1 0.686, accuracy 0.660, CV 0.608 +/- 0.015 (see `reports/phase2_new_split/`). |
| **Ahmed Fares** | `python run_model_comparison.py --grid large --data-dir data --reports-dir reports --artifacts-dir artifacts`, then `python scripts/build_phase3_artifacts.py ...`. Send `artifacts/candidates/`, `candidates.json` and `reports/` to Abanoub. |
| **Abanoub** | Phase 4 (calibration on train with grouped CV, threshold on validation, routing, final test once). |
| **Sama** | No code change; update the example texts and the disclaimer text; use `label_classes.json`. |
| **Youssef** | `test_duplicate_overlap_audit`: no `group_id` in more than one split (threshold 0.90); group-aware CV isolation test. |

## Timeline
| Date | Step |
|---|---|
| 2 Dec | Everyone switches files; Phase 2 and Phase 3 results regenerated; Phase 4 starts |
| 3 Dec | Phase 4 frozen (model, calibration, threshold, config) -> **single test evaluation** -> documentation |
| 4 Dec | Delivery |
