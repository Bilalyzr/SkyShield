"""Random Forest and XGBoost baselines for anomaly and attack-family detection.

Two tasks share one interface:

- ``binary``: is this window anomalous? Targets are 1 when the window's label
  is positive, 0 when it is clean.
- ``multiclass``: which family? Targets are the integer labels of
  ``config.TrackLabel`` (0 clean, 1 ghost, 2 drift, 3 replay, 4 icao_spoofing).

Metric keys follow ``config.EXPERIMENTS`` so results can be exported for E1
(baseline comparison) and E2 (attack-type breakdown) unchanged:

- binary ``detection_metrics``: precision, recall, macro_f1, weighted_f1,
  detection_rate, false_alarm_rate, roc_auc, pr_auc;
- multiclass ``multiclass_metrics``: accuracy, macro_f1, weighted_f1,
  per_class_recall, confusion_matrix, plus one-vs-rest ROC-AUC and PR-AUC.

Targets are encoded with ``LabelEncoder`` so that the class order of
probabilities is always the sorted order of the training labels.
"""

from __future__ import annotations

import joblib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, label_binarize
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from ml_pipeline import config
from ml_pipeline.models import BaseDetector, DETECTOR_REGISTRY

BINARY_TASK = "binary"
MULTICLASS_TASK = "multiclass"

RANDOM_FOREST = "random_forest"
XGBOOST = "xgboost"
LIGHTGBM = "lightgbm"

#: Shared defaults; ``train_baseline`` accepts overrides for every key.
DEFAULT_HYPERPARAMETERS: dict[str, dict] = {
    RANDOM_FOREST: {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "n_jobs": -1,
    },
    XGBOOST: {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "tree_method": "hist",
        "n_jobs": -1,
    },
    LIGHTGBM: {
        "n_estimators": 300,
        "max_depth": -1,  # unlimited - leaf-wise growth
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "class_weight": "balanced",
        "n_jobs": -1,
        "verbose": -1,  # suppress LightGBM stdout
    },
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def detection_metrics(
    y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5
) -> dict:
    """E1 metrics for a binary anomaly score at ``threshold``.

    ``detection_rate`` is the recall on attacked windows; ``false_alarm_rate``
    is the share of clean windows scored above the threshold.
    """
    y_true = np.asarray(y_true, dtype="int64")
    probability = np.asarray(probability, dtype="float64")
    if set(np.unique(y_true)) - {0, 1}:
        raise ValueError("detection_metrics expects binary targets in {0, 1}")
    predicted = (probability >= threshold).astype("int64")
    true_positive = int(((y_true == 1) & (predicted == 1)).sum())
    false_positive = int(((y_true == 0) & (predicted == 1)).sum())
    true_negative = int(((y_true == 0) & (predicted == 0)).sum())
    false_negative = int(((y_true == 1) & (predicted == 0)).sum())
    metrics = {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "detection_rate": float(recall_score(y_true, predicted, zero_division=0)),
        "false_alarm_rate": float(false_positive / (false_positive + true_negative)) if false_positive + true_negative else 0.0,
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predicted, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) == 2 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probability)) if len(np.unique(y_true)) == 2 else float("nan"),
        "threshold": float(threshold),
        "true_positives": true_positive,
        "false_positives": false_positive,
        "true_negatives": true_negative,
        "false_negatives": false_negative,
        "attacked_windows": int(y_true.sum()),
        "clean_windows": int((y_true == 0).sum()),
    }
    return metrics


def multiclass_metrics(y_true: np.ndarray, y_predicted: np.ndarray, probability: np.ndarray, classes: np.ndarray) -> dict:
    """E2 metrics for a multi-class attack-family prediction.

    ``probability`` columns follow the order of ``classes``. One-vs-rest AUCs
    are averaged over the classes present in ``y_true``.
    """
    y_true = np.asarray(y_true, dtype="int64")
    y_predicted = np.asarray(y_predicted, dtype="int64")
    probability = np.asarray(probability, dtype="float64")
    classes = np.asarray(classes)
    if len(classes) != probability.shape[1]:
        raise ValueError("probability must have one column per class")

    present = [index for index, class_ in enumerate(classes) if (y_true == class_).any()]
    # Every class, always: one the split does not hold has an undefined recall (NaN) and
    # no support. The per-seed dicts thereby share one schema, whatever each split holds,
    # and aggregate into one entry per class across the seeds.
    per_class_recall = {
        str(class_): float(recall_score(y_true == class_, y_predicted == class_, zero_division=0))
        if (y_true == class_).any() else float("nan")
        for class_ in classes
    }
    support = {str(class_): int((y_true == class_).sum()) for class_ in classes}
    matrix = confusion_matrix(y_true, y_predicted, labels=classes)

    if len(present) > 1:
        binarized = label_binarize(y_true, classes=list(classes))[:, present]
        roc_auc = float(roc_auc_score(binarized, probability[:, present], average="macro"))
        pr_auc = float(average_precision_score(binarized, probability[:, present], average="macro"))
    else:
        roc_auc = pr_auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "macro_f1": float(f1_score(y_true, y_predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_predicted, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_predicted, average="macro", zero_division=0)),
        "per_class_recall": per_class_recall,
        "per_class_support": support,
        "confusion_matrix": matrix.astype("int64").tolist(),
        "classes": [str(class_) for class_ in classes],
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineModel:
    """A trained estimator plus everything needed to reproduce its predictions."""

    name: str
    task: str
    estimator: object
    encoder: LabelEncoder
    feature_names: tuple[str, ...]
    seed: int
    hyperparameters: dict

    def _matrix(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            missing = [name for name in self.feature_names if name not in features.columns]
            if missing:
                raise ValueError(f"features lack the columns {missing}")
            return features[list(self.feature_names)].to_numpy(dtype="float64")
        matrix = np.asarray(features, dtype="float64")
        if matrix.shape[1] != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} feature columns, got {matrix.shape[1]}")
        return matrix

    def probabilities(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Class probabilities in the order of ``classes``."""
        return np.asarray(self.estimator.predict_proba(self._matrix(features)))

    @property
    def classes(self) -> np.ndarray:
        return np.asarray(self.encoder.classes_)

    def predict(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Decoded class labels."""
        encoded = np.asarray(self.estimator.predict(self._matrix(features)))
        return self.encoder.inverse_transform(encoded)

    def evaluate(self, features: pd.DataFrame | np.ndarray, targets) -> dict:
        """Metrics for ``targets`` given in the model's own task encoding."""
        matrix = self._matrix(features)
        encoded = self.encoder.transform(np.asarray(targets))
        predicted = np.asarray(self.estimator.predict(matrix))
        probability = np.asarray(self.estimator.predict_proba(matrix))
        if self.task == BINARY_TASK:
            return detection_metrics(encoded, probability[:, 1])
        return multiclass_metrics(encoded, predicted, probability, self.classes)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return anomaly probability [0,1] for each window row (BaseDetector interface)."""
        probs = self.probabilities(X)
        if self.task == BINARY_TASK:
            return np.asarray(probs[:, 1], dtype="float64")
        return np.asarray(1.0 - probs[:, 0], dtype="float64")

    def train(self, X_train: pd.DataFrame | np.ndarray, y_train: np.ndarray) -> None:
        """Fit or refit this baseline detector on training windows."""
        fitted = train_baseline(
            self.name,
            self.task,
            X_train,
            y_train,
            seed=self.seed,
            **self.hyperparameters,
        )
        object.__setattr__(self, "estimator", fitted.estimator)
        object.__setattr__(self, "encoder", fitted.encoder)
        object.__setattr__(self, "feature_names", fitted.feature_names)

    def save(self, path: Path | str) -> None:
        """Persist detector state via joblib."""
        save_baseline(self, path)

    @classmethod
    def load(cls, path: Path | str) -> "BaselineModel":
        """Load detector state from path."""
        return load_baseline(path)


def _make_estimator(name: str, task: str, seed: int, overrides: dict):
    if name not in DEFAULT_HYPERPARAMETERS:
        raise ValueError(f"unknown baseline {name!r}; choose from {sorted(DEFAULT_HYPERPARAMETERS)}")
    if task not in (BINARY_TASK, MULTICLASS_TASK):
        raise ValueError(f"unknown task {task!r}; choose from {[BINARY_TASK, MULTICLASS_TASK]}")
    hyperparameters = {**DEFAULT_HYPERPARAMETERS[name], **overrides, "random_state": seed}
    if name == RANDOM_FOREST:
        return RandomForestClassifier(**hyperparameters)
    if name == LIGHTGBM:
        return LGBMClassifier(**hyperparameters)
    hyperparameters["eval_metric"] = "logloss" if task == BINARY_TASK else "mlogloss"
    hyperparameters.setdefault("verbosity", 0)
    return XGBClassifier(**hyperparameters)


def train_baseline(
    name: str,
    task: str,
    features: pd.DataFrame | np.ndarray,
    targets,
    *,
    seed: int = config.DEFAULT_SEED,
    **overrides,
) -> BaselineModel:
    """Fit one baseline. ``targets`` are binary 0/1 or the integer track labels."""
    if name not in DEFAULT_HYPERPARAMETERS:
        raise ValueError(f"unknown baseline {name!r}; choose from {sorted(DEFAULT_HYPERPARAMETERS)}")
    if task not in (BINARY_TASK, MULTICLASS_TASK):
        raise ValueError(f"unknown task {task!r}; choose from {[BINARY_TASK, MULTICLASS_TASK]}")

    if isinstance(features, pd.DataFrame):
        feature_names = tuple(str(column) for column in features.columns)
        matrix = features.to_numpy(dtype="float64")
    else:
        matrix = np.asarray(features, dtype="float64")
        feature_names = tuple(f"feature_{index}" for index in range(matrix.shape[1]))

    targets = np.asarray(targets)
    encoder = LabelEncoder().fit(targets)
    encoded = encoder.transform(targets)
    estimator = _make_estimator(name, task, seed, overrides).fit(matrix, encoded)
    hyperparameters = {key: value for key, value in estimator.get_params().items() if key in DEFAULT_HYPERPARAMETERS[name]}
    return BaselineModel(
        name=name,
        task=task,
        estimator=estimator,
        encoder=encoder,
        feature_names=feature_names,
        seed=int(seed),
        hyperparameters={key: (value if value is not None else None) for key, value in hyperparameters.items()},
    )


def binary_targets(labels) -> np.ndarray:
    """1 for attacked windows, 0 for clean ones."""
    return (np.asarray(labels) > 0).astype("int64")


def save_baseline(model: BaselineModel, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_baseline(path: Path | str) -> BaselineModel:
    model = joblib.load(path)
    if not isinstance(model, BaselineModel):
        raise TypeError(f"{path} does not hold a {BaselineModel.__name__}")
    return model


DETECTOR_REGISTRY.update({
    RANDOM_FOREST: BaselineModel,
    XGBOOST: BaselineModel,
    LIGHTGBM: BaselineModel,
})
