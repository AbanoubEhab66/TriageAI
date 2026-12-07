# Project status against the agreed repository structure and Definition of Done

## Repository structure (plan section 8)
| Agreed item | Status |
|---|---|
| `README.md`, `requirements.txt` | present (`requirements.txt` has ranges; freeze exact versions with `scripts/pin_requirements.py` in the real environment) |
| `config/routing_config.json` | produced by `run_phase4.py` |
| `data/` | shared split files (not in the zip; hashes in `RESET_INSTRUCTIONS.md`) |
| `notebooks/` | 01 data and split, 03 model comparison, 04 evaluation and routing (Phase 2 is a script with reports in `reports/phase2_new_split/`) |
| `src/triageai/data.py`, `preprocessing.py`, `model.py`, `validation.py`, `evaluation.py` | present |
| `src/triageai/inference.py` (`TicketClassifier`), `routing.py` (`ConfidenceRouter`) | present (Phase 4) |
| `src/triageai/review.py` | optional, not needed |
| extra modules | `calibration.py`, `mlflow_utils.py` |
| `app/app.py` | Sama's demo (separate zip); switch it to `TicketClassifier` |
| `artifacts/` | candidates, `final_model.joblib`, `label_classes.json` |
| `docs/` | protocol, data limitations, this file; user manual, technical documentation, report, slides, infographic: Youssef |
| `tests/` | `test_validation`, `test_pipeline`, `test_evaluation`, `test_calibration`, `test_routing`, `test_inference`, `test_performance` present |

## Definition of Done (plan section 10)
| # | Item | Status |
|---|---|---|
| 1 | Pipeline and trained model for 10 queues | done |
| 2 | Duplicate check, group-aware split, overlap audit | done (threshold 0.90; audit in the data-quality summary) |
| 3 | Model comparison with grouped CV and validation | done (41 runs) |
| 4 | Calibration on train with grouped CV, raw vs calibrated on validation | done (`run_phase4.py`) |
| 5 | Threshold chosen on validation by the pre-declared rule | done (realistic slice, protocol) |
| 6 | Single test evaluation after freezing | **pending team confirmation** (`run_final_test.py --confirm-freeze`) |
| 7 | Macro-F1, per-class metrics, confusion matrix, routing metrics with intervals and per-queue analysis | done on validation; test after item 6 |
| 8 | Confidence score and adjustable threshold from the config | done |
| 9 | Clear AUTO / REVIEW separation | done (`ConfidenceRouter`) |
| 10 | Coverage, routing error, human review rate | done |
| 11 | Tests, system/integration testing, bugs in GitHub Issues | unit tests done; system testing and issues: Youssef and Sama |
| 12 | MLflow experiments reproducible | scripts log runs; Ahmed Ashraf / Fares re-run on the new split on their machines |
| 13 | Code in reusable modules | done |
| 14 | README, user manual, technical documentation, report, slides, infographic | README done; the rest: Youssef |
| 15 | Streamlit demo | Sama (switch from mock to `TicketClassifier`) |
| 16 | Honest statement of limits | `docs/data_limitations.md` |

## Phase 4 addendum
`docs/phase4_protocol_addendum_v2.md` records the business review of the threshold (validation only; test untouched). The operating threshold stays 0.78. Report: `reports/phase4_business/BUSINESS_REPORT.md`; notebook 05.

## Threshold decision
Current threshold: **0.69** with the robust v2 model (`docs/phase4_protocol_addendum_v4.md`; v3's 0.65 is superseded, see `threshold_history`). History in `config/routing_config.json` (`threshold_history`). The test set is still unread.
