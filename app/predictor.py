"""Glue between the Streamlit interface and the real TriageAI classifier (no Streamlit import here, so it can be tested)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:                      # lets the app run without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from triageai.inference import TicketClassifier         # noqa: E402
from triageai.validation import validate_ticket as _validate  # noqa: E402

MODEL_PATH = ROOT / "artifacts" / "final_model.joblib"
CONFIG_PATH = ROOT / "config" / "routing_config.json"
LABELS_PATH = ROOT / "artifacts" / "label_classes.json"
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


class UnsupportedLanguageError(ValueError):
    """The system classifies English tickets only."""


def ensure_english(subject, body):
    """Reject Arabic-script text (the model was trained on English tickets only)."""
    if ARABIC_RE.search(f"{subject or ''} {body or ''}"):
        raise UnsupportedLanguageError("Arabic input is not supported: please enter the ticket in English.")


def load_classifier(model_path=MODEL_PATH, config_path=CONFIG_PATH, labels_path=LABELS_PATH):
    """Load the calibrated model and the routing config. Raises FileNotFoundError with a clear message if a file is missing."""
    return TicketClassifier(model_path=model_path, config_path=config_path, labels_path=labels_path)


def analyze_ticket(classifier, subject, body):
    """Validate, check the language and predict. Returns the result dict (mode='MODEL')."""
    subject = "" if subject is None else str(subject).strip()
    body = "" if body is None else str(body).strip()
    _validate(subject, body)                                # raises ValueError('Empty ticket...') when both are empty
    ensure_english(subject, body)
    return classifier.predict(subject, body)
