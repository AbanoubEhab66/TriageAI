"""Confidence-aware routing: turns class probabilities into AUTO / REVIEW decisions.

The classifier knows nothing about routing and the router knows nothing about the classifier:
the router only receives a probability vector (in the order of the fixed label list) and a threshold.
Rule: confidence >= threshold -> AUTO, otherwise REVIEW (a confidence EQUAL to the threshold is AUTO).
"""
import json
from pathlib import Path

import numpy as np

AUTO, REVIEW = "AUTO", "REVIEW"


def load_routing_config(path="config/routing_config.json"):
    """Read the routing config and validate the threshold (must be a number in [0, 1])."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Routing config not found: {path}. Run Phase 4 (run_phase4.py) to create it.")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "threshold" not in cfg:
        raise ValueError(f"'threshold' is missing in {path}")
    t = float(cfg["threshold"])
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"Routing threshold must be between 0 and 1, got {t}")
    cfg["threshold"] = t
    return cfg


def save_routing_config(cfg, path="config/routing_config.json"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                    encoding="utf-8")
    return path


class ConfidenceRouter:
    """route(probabilities) -> {predicted_department, confidence, routing_status, top_2, top_3, threshold}."""

    def __init__(self, threshold, labels):
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Routing threshold must be between 0 and 1, got {threshold}")
        if len(labels) < 2:
            raise ValueError("At least two labels are required")
        self.threshold = threshold
        self.labels = list(labels)

    def route(self, proba):
        p = np.asarray(proba, dtype=float).ravel()
        if p.shape[0] != len(self.labels):
            raise ValueError(f"Expected {len(self.labels)} probabilities, got {p.shape[0]}")
        if not np.all(np.isfinite(p)):
            raise ValueError("Probabilities must be finite numbers")
        order = np.argsort(-p, kind="stable")[:3]
        confidence = float(p[order[0]])
        return {
            "predicted_department": self.labels[order[0]],
            "confidence": confidence,
            "routing_status": AUTO if confidence >= self.threshold else REVIEW,
            "top_2": [{"department": self.labels[i], "score": float(p[i])} for i in order[:2]],
            "top_3": [{"department": self.labels[i], "score": float(p[i])} for i in order],
            "threshold": self.threshold,
        }

    def route_many(self, proba):
        return [self.route(row) for row in np.asarray(proba, dtype=float)]
