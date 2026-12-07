# Phase 3 review (Ahmed Fares) - final, on the 0.90 split

## Verdict
The method is sound. The old results were produced on the 0.70 split and became invalid when the supervisor moved the near-duplicate
threshold to 0.90, so the full grid (41 runs) was **re-run on the new files** with his script (4 small patches) and the candidates were rebuilt.
Ahmed Fares should re-run both commands in `PHASE3_README.md` on his machine; results should match within ~0.003 macro-F1.

## Done correctly (unchanged)
* Grouped 5-fold CV (folds computed once, shared by all runs, no group crosses a fold), test set never read, validation used only to compare families,
  shared `build_pipeline`, MLflow logging with a split fingerprint.

## Problems found and what was done
| # | Problem | Fix |
|---|---|---|
| 1 | Dummy used `most_frequent` (confidence 1.0) but was documented as "class priors" | `strategy="prior"` |
| 2 | Confusion-matrix x labels overlapped | Shared `plot_confusion` |
| 3 | Argmax-CV can pick the edge of the grid | Optional `--selection one_std`; 1 alternate added (LogReg-balanced C=30) |
| 4 | `uni` / `uni_bi` hid that stop words are removed | `stop_words` column |
| 5 | Default `--grid` is `small` but results come from `--grid large` | Documented; grid logged as MLflow tag |
| 6 | `feature_comparison_1.csv` could not be reproduced from the shared files | Not used; ask which train.csv it used |
| 7 | Missing deliverables (notebook, saved models, labels, small/similar-class analysis, slice analysis) | `notebooks/03_model_comparison.ipynb`, `artifacts/`, `reports/` |

## Results on the 0.90 split (validation, uncalibrated)
| Candidate | Macro-F1 | Accuracy | Top-2 | CV macro-F1 |
|---|---|---|---|---|
| LinearSVC C=3 (official) | 0.713 | 0.692 | 0.802 | 0.633 +/- 0.011 |
| LogReg balanced C=300 (official) | 0.705 | 0.688 | 0.811 | 0.628 +/- 0.014 |
| LogReg balanced C=30 (alternate) | 0.701 | 0.681 | 0.810 | 0.622 +/- 0.015 |
| LogReg C=100 (official) | 0.684 | 0.685 | 0.814 | 0.618 +/- 0.011 |
| NaiveBayes alpha=0.001 (official) | 0.639 | 0.642 | 0.790 | 0.568 +/- 0.013 |

## The number that must accompany every result
Accuracy of the best candidate by similarity to the closest train ticket:
| Slice | Share of val | Accuracy |
|---|---|---|
| overall | 100% | 0.692 |
| realistic (cosine < 0.50) | 43% | **0.446** |
| 0.50-0.70 | 26% | 0.786 |
| 0.70-0.90 | 30% | 0.965 |

The gain from moving the threshold (0.50 split: about 0.29 macro-F1) comes from tickets that have a close sibling in train (accuracy 0.97);
on tickets without a close partner the accuracy is unchanged (about 0.44). Report both.
About 69% of all errors are confusions inside Technical / Product / Customer Service / IT.
