# Phase 2 - what changed and why

## Correctness fixes
| Change | Why |
|---|---|
| `TextPreprocessor.transform("some text")` now treats a single string as one ticket | Before, a plain string was iterated **character by character** (silent wrong predictions) |
| `safe_str` also handles `pd.NA` | Before, `pd.NA` became the literal text `"<NA>"` |
| MLflow: `split_ref` default "v1 ..." replaced by `split_sha256` (fingerprint of the split CSVs) + `git_commit` | The old fixed label stayed the same even if the split changed (the near-duplicate threshold is still provisional), so runs could be compared by mistake |
| MLflow DB path is `<repo>/mlflow.db` (or `MLFLOW_TRACKING_URI`), not relative to the current folder | Running from another folder silently created a second, empty DB |
| Test uses `sqlite:///{path.as_posix()}` | The old form breaks on Windows paths |
| `feature_comparison.csv` is written to `reports/` | The script wrote to the repo root, the docs said `reports/` |
| `run_feature_experiments.py` stops if any `group_id` is in both train and val | Cheap runtime guard against duplicate leakage (agreement #14) |

## Missing items from the plan
| Added | Why |
|---|---|
| `save_pipeline` / `load_pipeline` (joblib, stores class order + sklearn version, warns on version mismatch) | Agreed interface; Phase 3 saves the best model, Phases 4-5 load it |
| `validation.py` (`is_valid_input`, `validate_ticket`) | Planned file; clear error message for empty tickets (test case 4) |
| `FEATURE_CONFIGS` in `model.py` | One definition of the compared configs, reusable in Phase 3 |
| Config `tfidf_uni_bi_stopwords_noclean` + `reports/cleaning_stats.csv` | Plan asks for cleaning that is "justified": this measures its effect and how many tickets contain URLs/emails |
| `per_class_metrics()` + per-class metrics logged per run | Plan asks for per-class metrics; one naming convention (`f1__<queue>`) |
| `calibration_method`, `routing_error_ci_low/high` names in `log_experiment` docs | Needed by Phase 4 (calibration + Wilson CI) |
| `per_class_best.csv`, `confusion_matrix_best.png`, `top_confusions_best.csv` | Macro F1 is ~0.5: shows which queues are confused before anyone tunes |
| New tests: vectorizer fitted on train only, no group overlap in CV, save/load round-trip, missing model file, fingerprint | Leakage and persistence were untested |
| `pyproject.toml` (pytest `pythonpath`), `scripts/pin_requirements.py` | Tests run without path hacks; exact versions can be frozen from the real environment |

## Layout
Moved to `src/triageai/` as in the agreed repository structure (`preprocessing.py`, `validation.py`, `model.py`).
`src/pipeline.py` -> `triageai/model.py`; imports change from `from src.pipeline import ...` to `from triageai.model import ...`.

## requirements.txt
* `nltk` removed: nothing imports it (stop words come from scikit-learn).
* Version ranges added; `joblib==1.6.0` kept. Run `python scripts/pin_requirements.py` in your environment to produce `requirements.lock.txt` with exact versions.

## Reading of the results (reports/feature_comparison.csv is unchanged)
* Bigrams: clear gain (Val +9.3 pts, CV +7.4 pts vs unigrams).
* Stop words: **no consistent effect** (unigrams: -0.8 pt Val / -0.4 pt CV; bigrams: +1.3 pt Val / +0.6 pt CV; CV std is about 0.5 pt).
  `RECOMMENDED_CONFIG` keeps stop words because it is best on both, but the difference is within noise.
* BoW is worse than TF-IDF with the same n-grams.

## Not verified
Tested on synthetic data with the same columns (scores meaningless) and with a stand-in for MLflow.
Re-run `pytest` and `run_feature_experiments.py` on the real split before relying on it.
