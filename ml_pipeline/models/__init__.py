"""Tabular and deep sequence detectors behind one detector interface."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class BaseDetector(Protocol):
    """Interface every served detector must satisfy.

    Registering a new detector:
    1. Implement predict_proba() returning (n_windows,) scores.
    2. Add entry to DETECTOR_REGISTRY.
    3. Set "served_detector": "your_key" in serving/manifest.json.
    """

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly probability [0,1] for each window row."""
        ...

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Fit or fine-tune on training windows."""
        ...

    def save(self, path: Path) -> None:
        """Persist detector state (joblib or torch.save)."""
        ...

    @classmethod
    def load(cls, path: Path) -> "BaseDetector":
        """Load detector state from path."""
        ...


# Map manifest keys -> detector loader; populated by baselines / sequence_model.
DETECTOR_REGISTRY: dict[str, type] = {}
