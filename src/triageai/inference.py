"""TicketClassifier: the single prediction entry point for the app and for evaluation.

predict(subject, body) returns:
{
    predicted_department,
    confidence,
    routing_status,
    top_2: [{department, score}, ...],
    top_3: [{department, score}, ...],
    mode,
    threshold
}
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .model import load_pipeline
from .routing import ConfidenceRouter, load_routing_config
from .validation import validate_ticket


class TicketClassifier:
    def __init__(self, model_path="artifacts/final_model.joblib", config_path="config/routing_config.json",
                 labels_path=None, threshold=None):
        self.model, meta = load_pipeline(model_path, return_metadata=True)
        cfg = load_routing_config(config_path)
        labels = meta.get("classes") or meta.get("labels")
        if labels_path is not None:
            file_labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
            if labels is not None and list(labels) != list(file_labels):
                raise ValueError("Label order in the model does not match the labels file")
            labels = file_labels
        if labels is None:
            raise ValueError("No label list found in the model metadata; pass labels_path")
        if list(self.model.classes_) != list(labels):
            raise ValueError("Model class order differs from the fixed label order")
        self.labels = list(labels)
        self.config = cfg
        self.router = ConfidenceRouter(cfg["threshold"] if threshold is None else threshold, self.labels)

    def predict_proba(self, subject, body):
        validate_ticket(subject, body)
        frame = pd.DataFrame({"subject": [subject], "body": [body]})
        proba = np.asarray(self.model.predict_proba(frame))[0]
        if not np.all(np.isfinite(proba)):
            raise RuntimeError("The model returned non-finite probabilities")
        return proba

    def predict(self, subject, body):
        if hasattr(self.model, "predict_scores"):          # robust v2: ordering and confidence are separate outputs
            validate_ticket(subject, body)
            ranking, conf = self.model.predict_scores(pd.DataFrame({"subject": [subject], "body": [body]}))
            result = self.router.route(ranking[0])
            result["confidence"] = float(conf[0])
            result["routing_status"] = "AUTO" if result["confidence"] >= self.router.threshold else "REVIEW"
        else:
            result = self.router.route(self.predict_proba(subject, body))
        result["mode"] = "MODEL"
        return result
