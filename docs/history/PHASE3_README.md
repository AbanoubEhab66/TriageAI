# Phase 3 - Model Development (package)

## Frozen inputs
* Near-duplicate threshold: **cosine >= 0.90** (supervisor decision). Hashes of the shared files are in `RESET_INSTRUCTIONS.md`
  and `split_provenance.json` (Phase 1). `split_sha256` (train+val fingerprint) is stored in `artifacts/candidates.json` and logged to MLflow.
* If the split files change, every number here changes: re-run both commands below.

## What is in this package
| Path | Content |
|---|---|
| `run_model_comparison.py` | Ahmed Fares's comparison script (4 small patches, see `PHASE3_REVIEW.md`) |
| `scripts/build_phase3_artifacts.py` | Builds candidates, models, per-class tables, confusion matrices, similarity-slice results, analysis from the comparison table |
| `notebooks/03_model_comparison.ipynb` | Model-development notebook (reads the saved results) |
| `reports/model_comparison.csv` | All 41 runs |
| `reports/candidates.csv`, `artifacts/candidates.json` | Official candidates (best grouped-CV macro-F1 per family) + 2 regularised alternates |
| `reports/per_class_*.csv`, `confusion_matrix_*.png`, `top_confusions_*.csv`, `val_scores_*.csv` | Validation analysis per candidate |
| `reports/results_by_similarity_slice.csv` | Accuracy / macro-F1 by similarity to train (overall, realistic slice, 0.50-0.70, 0.70-0.90) |
| `reports/small_and_similar_classes_analysis.md` | Plan item 9 |
| `reports/probability_support.csv` | Which models give probabilities (plan item 10) |
| `reports/reproduction_check.csv` | Rebuilt candidates vs comparison table |
| `artifacts/candidates/*.joblib`, `best_model.joblib`, `label_classes.json` | Uncalibrated pipelines fitted on train only; fixed label order |

## Re-run
```bash
python run_model_comparison.py --grid large --data-dir data --reports-dir reports --artifacts-dir artifacts
python scripts/build_phase3_artifacts.py --results reports/model_comparison.csv --data-dir data \
       --reports-dir reports --artifacts-dir artifacts
```
Neither script reads `test.csv`. The default grid of `run_model_comparison.py` is `small`: always pass `--grid large`.
The builder expects `data/similarity_to_train_val_test.csv` (Phase 1 output) for the slice table.

## Load a candidate
```python
from triageai.model import load_pipeline
pipe, meta = load_pipeline("artifacts/candidates/LogReg_balanced__uni_bi__C30.joblib", return_metadata=True)
proba = pipe.predict_proba(df[["subject", "body"]])      # columns follow meta["classes"] = label_classes.json
```
`LinearSVC` has no `predict_proba`: it must be wrapped in `CalibratedClassifierCV` in Phase 4.

## Reporting rule
Always report the overall validation number **and** the realistic slice (`max_cosine_to_train < 0.50`).
