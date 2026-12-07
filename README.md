# TriageAI - confidence-aware support ticket classification

Prototype that reads a support ticket (subject + body), predicts one of 10 departments, estimates how reliable the prediction is and decides
between **AUTO** (route automatically) and **REVIEW** (human review, with the 3 most plausible departments shown). Not a production system and not connected to any ticketing platform.

## Data
Customer IT Support - Ticket Dataset (Kaggle, Tobias Bueck / Softoft, CC BY 4.0), English tickets only (16,338). Many tickets are re-worded versions of the same
scenario, and some labels do not match the content: see `docs/data_limitations.md`. Group-aware split, near-duplicate threshold cosine 0.90, `random_state=42`.
**Every result is reported for all tickets and for the realistic slice** (tickets with no close partner in train).

## Layout
| Path | Content |
|---|---|
| `src/triageai/` | `data`, `validation`, `preprocessing`, `model` (pipeline + save/load), `calibration`, `evaluation`, `robust` (**v2 model**), `routing` (`ConfidenceRouter`), `inference` (`TicketClassifier`), `mlflow_utils` |
| `config/routing_config.json` | threshold, calibration method, model/labels paths, validation metrics (test metrics filled once) |
| `artifacts/` | `final_model.joblib` (robust v2, fitted on train only), `legacy_model_v1.joblib` (previous model, kept for comparison), `label_classes.json`, Phase 3 `candidates/` |
| `reports/` | Phase 2 / 3 / 4 tables and figures |
| `notebooks/` | 01 data and split, 03 model comparison, 04 evaluation and routing, 05 business threshold analysis |
| `docs/` | `phase4_protocol.md` (rules fixed before results), `phase4_protocol_addendum_v2.md` (business review of the threshold), `data_limitations.md`, `project_status.md` |
| `app/` | Streamlit interface connected to the real model (`app.py`, `predictor.py`, validation examples) |
| `tests/` | validation, pipeline, evaluation, calibration, routing, inference, performance, app smoke test |
| `run_*.py`, `scripts/` | experiment scripts (see below) |

## Use
```python
from triageai.inference import TicketClassifier
clf = TicketClassifier()                       # artifacts/final_model.joblib + config/routing_config.json
clf.predict("Cannot log in", "I changed my password but cannot log in")
# {'predicted_department': ..., 'confidence': ..., 'routing_status': 'AUTO' | 'REVIEW',
#  'top_2': [{'department': ..., 'score': ...}, ...], 'mode': 'MODEL', 'threshold': ...}
```
A ticket is valid if the subject OR the body has text; both empty raises a clear error. `confidence >= threshold` means AUTO.

## Run the app
```bash
python -m pip install -r requirements.txt && python -m pip install -e .
python -m streamlit run app/app.py
```
Step-by-step guide in Arabic: `SETUP_GUIDE_AR.md`. Current routing threshold: 0.69 (`docs/phase4_protocol_addendum_v4.md`).

## Reproduce
> **v2 (current model):** `python scripts/build_robust_model.py` (about 2 minutes, train + validation only) rebuilds `artifacts/final_model.joblib`, the threshold in `config/routing_config.json` and `reports/phase5_robust/`.
> The commands below reproduce the **v1** history. `run_phase4.py` would overwrite the v2 model, so it now refuses to run unless you pass `--legacy-v1`.

```bash
pip install -r requirements.txt && pip install -e .
python run_feature_experiments.py --data-dir data --reports-dir reports            # Phase 2
python run_model_comparison.py --grid large --data-dir data --reports-dir reports --artifacts-dir artifacts   # Phase 3
python scripts/build_phase3_artifacts.py --results reports/model_comparison.csv --data-dir data --reports-dir reports --artifacts-dir artifacts
python run_phase4.py --data-dir data --artifacts-dir artifacts --reports-dir reports/phase4 --config config/routing_config.json   # Phase 4
python scripts/make_phase4_extras.py --data-dir data --artifacts-dir artifacts --reports-dir reports/phase4
python scripts/run_business_threshold_analysis.py && python scripts/make_business_report.py      # addendum v2 (validation only)
python run_final_test.py --confirm-freeze          # ONCE, after everything is frozen
pytest
```

## Notes shown to users
* Confidence is a model output, not a guarantee of correctness.
* The dataset may not represent all real-world support tickets.
