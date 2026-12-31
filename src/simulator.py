"""Synthetic industrial motor telemetry for the SentinelSense demo."""
from __future__ import annotations
import numpy as np
import pandas as pd

FAULTS = ["Overheating", "Excess vibration", "Electrical overload", "Speed drop"]

def generate_telemetry(n: int = 180, fault: str = "None", seed: int = 7) -> pd.DataFrame:
    """Generate a reproducible synthetic motor run. No physical sensors are read."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    temperature = 48 + 2.2 * np.sin(t / 17) + rng.normal(0, 1.1, n)
    vibration = 1.7 + 0.18 * np.sin(t / 9) + rng.normal(0, 0.10, n)
    current = 4.2 + 0.25 * np.sin(t / 13) + rng.normal(0, 0.13, n)
    rpm = 1480 + 12 * np.sin(t / 20) + rng.normal(0, 7, n)

    # Inject a simulated fault into the final 35% of the run.
    start = int(n * 0.65)
    if fault == "Overheating":
        temperature[start:] += np.linspace(8, 27, n - start)
    elif fault == "Excess vibration":
        vibration[start:] += np.linspace(1.0, 4.2, n - start)
    elif fault == "Electrical overload":
        current[start:] += np.linspace(1.2, 4.0, n - start)
        temperature[start:] += np.linspace(2, 8, n - start)
    elif fault == "Speed drop":
        rpm[start:] -= np.linspace(100, 420, n - start)
        current[start:] += np.linspace(0.5, 1.8, n - start)

    return pd.DataFrame({
        "sample": t + 1,
        "temperature_c": np.round(temperature, 2),
        "vibration_mm_s": np.round(np.maximum(vibration, 0.05), 3),
        "current_a": np.round(np.maximum(current, 0.05), 2),
        "rpm": np.round(np.maximum(rpm, 0), 1),
    })
