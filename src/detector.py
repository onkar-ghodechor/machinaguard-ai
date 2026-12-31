"""Anomaly detection and an explainable demo health score."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["temperature_c", "vibration_mm_s", "current_a", "rpm"]

def train_detector(seed: int = 21) -> IsolationForest:
    """Train on synthetic healthy examples (replace with validated data in real use)."""
    rng = np.random.default_rng(seed)
    n = 1200
    healthy = pd.DataFrame({
        "temperature_c": rng.normal(48, 2.0, n),
        "vibration_mm_s": rng.normal(1.7, 0.18, n),
        "current_a": rng.normal(4.2, 0.25, n),
        "rpm": rng.normal(1480, 14, n),
    })
    model = IsolationForest(n_estimators=150, contamination=0.06, random_state=seed)
    model.fit(healthy[FEATURES])
    return model

def add_diagnostics(data: pd.DataFrame, model: IsolationForest) -> pd.DataFrame:
    result = data.copy()
    result["ai_anomaly"] = model.predict(result[FEATURES]) == -1

    # Transparent demo score; thresholds are illustrative, not industrial limits.
    penalty = (
        np.clip((result["temperature_c"] - 55) * 1.5, 0, 35)
        + np.clip((result["vibration_mm_s"] - 2.2) * 12, 0, 35)
        + np.clip((result["current_a"] - 5.0) * 7, 0, 20)
        + np.clip((1400 - result["rpm"]) * 0.04, 0, 20)
    )
    result["health_score"] = np.clip(100 - penalty, 0, 100).round().astype(int)
    result["status"] = np.select(
        [result["health_score"] < 55, result["health_score"] < 80, result["ai_anomaly"]],
        ["Critical", "Warning", "AI anomaly"],
        default="Healthy",
    )
    return result
