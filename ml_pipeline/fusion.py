"""Calibrated meta-fusion of the three detection evidence streams (PRD F8).

One logistic regression combines, per window:

- ``ml_anomaly``: the statistical detector's anomaly score (by default the
  XGBoost binary attacked-window probability),
- ``physics``: the physics rule engine's continuous risk from
  :func:`ml_pipeline.physics.assess_windows`,
- ``cross_source``: the ADS-B versus GNSS position consistency of the window's
  messages, as a 0-1 score from :func:`cross_source_window_scores`.

The combined probability is calibrated post hoc (Platt scaling or isotonic
regression) on a held-out calibration split, so it is a probability rather
than a raw score. The alert threshold is placed at the empirically calibrated
position that keeps the false-alarm rate on clean calibration windows within
a configurable budget.

Outputs are the operator-facing quantities:

- **risk score**: the calibrated probability mapped to 0-100,
- **confidence**: ``2 · max(p, 1-p) − 1``, the probability margin of the
  verdict in [0, 1]; 0 at p = 0.5, 1 when the calibrated model is certain.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression

from ml_pipeline import config

COMPONENT_NAMES: tuple[str, ...] = ("ml_anomaly", "physics", "cross_source")

PLATT = "sigmoid"
ISOTONIC = "isotonic"
NONE = "none"
CALIBRATION_METHODS = (PLATT, ISOTONIC, NONE)

#: Residual at which the cross-source score saturates at 1.0.
DEFAULT_CROSS_SOURCE_SCALE_M = 1000.0


def threshold_at_far(clean_scores: np.ndarray, target_far: float) -> float:
    """Smallest score whose share of clean ``clean_scores`` at or above it stays within ``target_far``.

    The k-th largest score bounds the alerts, but calibrated scores tie in
    whole groups (isotonic steps), so the threshold sits just *above* it:
    ``nextafter`` guarantees at most ``k`` clean scores reach the threshold
    even when many share that value.
    """
    if not 0.0 < target_far < 1.0:
        raise ValueError("target_far must be in (0, 1)")
    ordered = np.sort(np.asarray(clean_scores, dtype="float64"))
    if len(ordered) == 0:
        raise ValueError("no clean scores to calibrate against")
    allowed = max(1, int(np.floor(target_far * len(ordered))))
    return float(np.nextafter(ordered[-allowed], np.inf))


def cross_source_window_scores(
    windows: pd.DataFrame,
    consistency: pd.DataFrame,
    window_size: int,
    scale_m: float = DEFAULT_CROSS_SOURCE_SCALE_M,
) -> np.ndarray:
    """Cross-source score per window: the worst message residual in the window.

    ``consistency`` is the per-message table of
    :func:`ml_pipeline.gnss_module.cross_source_consistency`. Its residuals are
    normalised by ``scale_m`` into 0-1, the rolling maximum over each
    aircraft's last ``window_size`` messages is taken, and the result is joined
    to the windows on ``(icao24, timestamp)`` — a window's last message is
    itself a message, so the join is exact. Windows without a match (no GNSS
    record for that message) conservatively score 0: absence of evidence is
    not evidence of an attack.
    """
    scores = np.zeros(len(windows), dtype="float64")
    if len(windows) == 0 or consistency.empty:
        return scores
    messages = consistency.sort_values(["icao24", "timestamp"], kind="stable").copy()
    normalised = (messages["residual_h_m"] / scale_m).clip(0.0, 1.0)
    messages["cross_source"] = (
        normalised.groupby(messages["icao24"], sort=False).rolling(window_size, min_periods=1).max()
        .reset_index(level=0, drop=True)
    )
    merged = windows.merge(messages[["icao24", "timestamp", "cross_source"]], on=["icao24", "timestamp"], how="left")
    return np.nan_to_num(merged["cross_source"].to_numpy(dtype="float64"), nan=0.0)


class FusionModel:
    """The fitted meta-fusion: logistic regression, calibrator and alert threshold."""

    def __init__(
        self,
        logistic: LogisticRegression,
        calibrator: CalibratedClassifierCV | None,
        threshold: float,
        target_far: float,
        method: str,
        component_names: tuple[str, ...] = COMPONENT_NAMES,
    ):
        self.logistic = logistic
        self.calibrator = calibrator
        self.threshold = threshold
        self.target_far = target_far
        self.method = method
        self.component_names = tuple(component_names)

    # -- fitting -----------------------------------------------------------

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame | np.ndarray,
        train_labels: np.ndarray,
        calibration: pd.DataFrame | np.ndarray,
        calibration_labels: np.ndarray,
        *,
        method: str = ISOTONIC,
        target_far: float = config.TARGET_FALSE_ALARM_RATE,
    ) -> FusionModel:
        """Fit on the training windows, calibrate and threshold on held-out windows.

        The calibration split must contain both clean and attacked windows for
        isotonic regression to have support across the score range.
        """
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"unknown calibration method {method!r}; choose from {CALIBRATION_METHODS}")
        x_train = _matrix(train, COMPONENT_NAMES)
        x_cal = _matrix(calibration, COMPONENT_NAMES)
        y_train = np.asarray(train_labels).astype("int64")
        y_cal = np.asarray(calibration_labels).astype("int64")
        for name, values in (("train", y_train), ("calibration", y_cal)):
            if len(np.unique(values)) < 2:
                raise ValueError(f"the {name} split must contain clean and attacked windows")

        logistic = LogisticRegression(max_iter=1000, random_state=config.DEFAULT_SEED).fit(x_train, y_train)
        if method == NONE:
            calibrator = None
            probabilities = logistic.predict_proba(x_cal)[:, 1]
        else:
            # The frozen estimator keeps the fitted regression fixed while the
            # calibrator is fit on the held-out split (the old cv="prefit").
            calibrator = CalibratedClassifierCV(FrozenEstimator(logistic), method=method).fit(x_cal, y_cal)
            probabilities = calibrator.predict_proba(x_cal)[:, 1]
        threshold = threshold_at_far(probabilities[y_cal == 0], target_far)
        return cls(logistic, calibrator, threshold, float(target_far), method)

    # -- inference ---------------------------------------------------------

    def probabilities(self, components: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Calibrated probability that each window is attacked."""
        matrix = _matrix(components, self.component_names)
        if self.calibrator is None:
            return self.logistic.predict_proba(matrix)[:, 1]
        return self.calibrator.predict_proba(matrix)[:, 1]

    def risk(self, components: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Fused risk score in ``config.RISK_SCORE_RANGE`` (0-100)."""
        risk = config.RISK_SCORE_RANGE[0] + self.probabilities(components) * (
            config.RISK_SCORE_RANGE[1] - config.RISK_SCORE_RANGE[0]
        )
        return np.clip(risk, *config.RISK_SCORE_RANGE)

    def confidence(self, components: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Probability margin of the verdict in [0, 1]."""
        probabilities = self.probabilities(components)
        return 2.0 * np.maximum(probabilities, 1.0 - probabilities) - 1.0

    def predict(self, components: pd.DataFrame | np.ndarray, threshold: float | None = None) -> np.ndarray:
        return self.probabilities(components) >= (self.threshold if threshold is None else threshold)

    # -- persistence -------------------------------------------------------

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path | str) -> FusionModel:
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not hold a {cls.__name__}")
        return model

    # -- reporting ---------------------------------------------------------

    def weights(self) -> dict[str, float]:
        """The logistic coefficient per component; positive means the component raises risk."""
        return {name: float(weight) for name, weight in zip(COMPONENT_NAMES, self.logistic.coef_[0])}


def _matrix(components: pd.DataFrame | np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    if isinstance(components, pd.DataFrame):
        missing = [name for name in names if name not in components.columns]
        if missing:
            raise ValueError(f"components lack the columns {missing}")
        return components[list(names)].to_numpy(dtype="float64")
    matrix = np.asarray(components, dtype="float64")
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError(f"components must be a matrix with {len(names)} columns")
    return matrix


def make_components(ml_anomaly, physics_risk, cross_source) -> pd.DataFrame:
    """Bundle the three evidence streams into one frame in canonical column order."""
    lengths = {len(np.asarray(ml_anomaly)), len(np.asarray(physics_risk)), len(np.asarray(cross_source))}
    if len(lengths) != 1:
        raise ValueError("the three component arrays must have equal length")
    return pd.DataFrame(
        {
            COMPONENT_NAMES[0]: np.asarray(ml_anomaly, dtype="float64"),
            COMPONENT_NAMES[1]: np.asarray(physics_risk, dtype="float64"),
            COMPONENT_NAMES[2]: np.asarray(cross_source, dtype="float64"),
        }
    )
