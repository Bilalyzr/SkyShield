"""Explainability: SHAP and gradient attributions for alerts (PRD F9).

Two attribution families:

- :func:`explain_tabular` uses SHAP's TreeExplainer on the Random Forest and
  XGBoost baselines (the regression-ready exact solution for tree ensembles).
- :func:`sequence_attribution` differentiates the LSTM classifier's class
  score with respect to its input channels — a saliency attribution per
  channel, averaged over the window's messages.
  :func:`fusion_component_importance` permutes each fusion component across the
  evaluation set and measures the drop it causes.

Every attribution is rendered through :func:`human_name` into the operator
vocabulary ("peak position-implied ground speed over the window"), and
:func:`explain_alert` assembles the top-5 risk drivers of one alert.
:func:`attack_mechanic_agreement` implements E9: it measures how often the top
drivers of an attacked window are features of the mechanic its attack family
actually disturbs.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from ml_pipeline import config, features, fusion as fusion_module
from ml_pipeline.models import sequence_model

TOP_K = 5

_SERIES_TEXT: dict[str, str] = {
    "altitude": "barometric altitude",
    "speed_mps": "reported ground speed",
    "vertical_rate_mps": "vertical rate",
    "dt_s": "message inter-arrival time",
    "distance_m": "distance between consecutive positions",
    "implied_speed_mps": "position-implied ground speed",
    "implied_accel_mps2": "position-implied acceleration",
    "along_accel_mps2": "along-track acceleration",
    "cross_accel_mps2": "turn (cross-track) acceleration",
    "horizontal_accel_mps2": "total horizontal acceleration",
    "abs_turn_rate_dps": "turn rate",
    "vertical_rate_delta_mps": "change in vertical rate",
    "implied_vertical_rate_mps": "altitude-implied vertical rate",
    "course_track_error_deg": "course-versus-track mismatch",
}
_STAT_TEXT: dict[str, str] = {"mean": "mean", "std": "variability", "min": "minimum", "max": "peak"}
_CHANNEL_TEXT: dict[str, str] = {
    "altitude": "barometric altitude",
    "speed_mps": "reported ground speed",
    "vertical_rate_mps": "vertical rate",
    "dt_s": "message timing",
    "distance_m": "position displacement",
    "implied_speed_mps": "position-implied ground speed",
    "along_accel_mps2": "along-track acceleration",
    "turn_rate_dps": "turn rate",
    "horizontal_accel_mps2": "total horizontal acceleration",
}

#: Window features whose disturbance is the signature of each family (E9).
ATTACK_FEATURE_GROUPS: dict[config.AttackType, frozenset[str]] = {
    config.AttackType.GHOST: frozenset(
        {"course_track_error_deg", "speed_mps", "implied_speed_mps", "distance_m"}
    ),
    config.AttackType.DRIFT: frozenset(
        {"implied_speed_mps", "course_track_error_deg", "distance_m", "implied_accel_mps2"}
    ),
    config.AttackType.REPLAY: frozenset(
        {"implied_speed_mps", "implied_accel_mps2", "dt_s", "distance_m"}
    ),
    config.AttackType.ICAO_SPOOFING: frozenset(
        {"implied_speed_mps", "distance_m", "dt_s", "course_track_error_deg"}
    ),
}


def human_name(feature: str) -> str:
    """A window feature or channel name in operator language."""
    if feature in _CHANNEL_TEXT:
        return _CHANNEL_TEXT[feature]
    parts = feature.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in _STAT_TEXT and parts[0] in _SERIES_TEXT:
        return f"{_STAT_TEXT[parts[1]]} {_SERIES_TEXT[parts[0]]} over the window"
    return feature.replace("_", " ")


def _base_name(feature: str) -> str:
    """The series a window feature was aggregated from."""
    parts = feature.rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[1] in _STAT_TEXT else feature


def _ranked(features: np.ndarray, values: np.ndarray, top_k: int) -> list[dict]:
    order = np.argsort(-np.abs(values), kind="stable")[:top_k]
    return [
        {"rank": rank + 1, "feature": str(features[position]), "description": human_name(str(features[position])),
         "value": float(values[position])}
        for rank, position in enumerate(order)
    ]


# ---------------------------------------------------------------------------
# Tabular SHAP
# ---------------------------------------------------------------------------


def explain_tabular(
    model, rows: pd.DataFrame, top_k: int = TOP_K, class_index: int | None = None
) -> list[list[dict]]:
    """Per-row top-k SHAP drivers of the tabular detector.

    ``class_index`` selects the explained class of a multi-class model; it
    defaults to the attacked class of a binary model and to each row's
    predicted class otherwise.
    """
    import shap  # heavy import; only paid where explanations are produced

    missing = [name for name in model.feature_names if name not in rows.columns]
    if missing:
        raise ValueError(f"rows lack the feature columns {missing}")
    matrix = rows[list(model.feature_names)].to_numpy(dtype="float64")
    explained = class_index
    if explained is None:
        classes = list(model.classes)
        explained = classes.index(max(classes)) if len(classes) == 2 else None

    shap_values = np.asarray(shap.TreeExplainer(model.estimator).shap_values(matrix))
    if shap_values.ndim == 3:  # (rows, features, classes)
        if explained is None:
            explained = int(np.asarray(model.estimator.predict(matrix)).astype("int64")[0])
        values = shap_values[:, :, explained]
    elif shap_values.ndim == 2:
        values = shap_values
    else:  # some estimators return a list per class
        values = np.asarray(shap_values[explained if explained is not None else 1])

    return [_ranked(np.asarray(model.feature_names), row, top_k) for row in values]


# ---------------------------------------------------------------------------
# Sequence gradients
# ---------------------------------------------------------------------------


def sequence_attribution(
    model, sequences: np.ndarray, top_k: int = TOP_K, batch_size: int = 512
) -> list[list[dict]]:
    """Per-window top-k channel saliency of the LSTM classifier.

    The gradient of the predicted class score with respect to each input
    channel, averaged over the window's messages: which measurement streams
    drive this verdict.
    """
    channels = np.array(features.SEQUENCE_CHANNELS)
    attributions: list[np.ndarray] = []
    tensor = torch.tensor(np.array(sequences, dtype="float32", copy=True))
    model.eval()
    for start in range(0, len(tensor), batch_size):
        batch = tensor[start : start + batch_size].requires_grad_(True)
        logits = model(batch)
        targets = logits.argmax(dim=1)
        score = logits.gather(1, targets[:, None]).sum()
        gradient, = torch.autograd.grad(score, batch)
        attributions.append(gradient.abs().mean(dim=1).detach().numpy())
    rows = np.concatenate(attributions)
    return [_ranked(channels, row, top_k) for row in rows]


# ---------------------------------------------------------------------------
# Fusion permutation importance
# ---------------------------------------------------------------------------


def fusion_component_importance(
    model: fusion_module.FusionModel,
    components: pd.DataFrame,
    top_k: int = 3,
    seed: int = config.DEFAULT_SEED,
) -> list[dict]:
    """Permutation importance of each fusion component.

    Shuffling one component's values across the evaluation set destroys its
    alignment with the windows; the drop in mean fused risk that follows is
    that component's contribution to the current verdicts.
    """
    baseline = float(np.mean(model.risk(components)))
    rng = np.random.default_rng(seed)
    importance = []
    for name in fusion_module.COMPONENT_NAMES:
        shuffled = components.copy()
        shuffled[name] = rng.permutation(shuffled[name].to_numpy())
        importance.append(
            {
                "component": name,
                "mean_risk_drop": baseline - float(np.mean(model.risk(shuffled))),
                "logistic_weight": float(model.weights()[name]),
            }
        )
    importance.sort(key=lambda entry: -abs(entry["mean_risk_drop"]))
    return importance[:top_k]


# ---------------------------------------------------------------------------
# Alerts and E9
# ---------------------------------------------------------------------------


def explain_alert(
    *,
    tabular_model,
    row: pd.DataFrame,
    sequence_model_trained,
    sequence: np.ndarray,
    fusion_model: fusion_module.FusionModel | None = None,
    components: pd.DataFrame | None = None,
    top_k: int = TOP_K,
) -> dict:
    """The top risk drivers of one alert, ready for the API and the console."""
    if len(row) != 1 or len(sequence) != 1:
        raise ValueError("explain_alert explains exactly one window")
    explanation = {
        "banner": config.SAFETY_BANNER,
        "icao24": str(row["icao24"].iloc[0]),
        "timestamp": row["timestamp"].iloc[0].isoformat(),
        "tabular": explain_tabular(tabular_model, row, top_k=top_k)[0],
        "sequence": sequence_attribution(sequence_model_trained, sequence, top_k=top_k)[0],
    }
    if fusion_model is not None and components is not None:
        explanation["fusion_components"] = fusion_component_importance(fusion_model, components)
    return explanation


def attack_mechanic_agreement(
    explanations: Sequence[Sequence[dict]],
    families: Sequence[config.AttackType],
    top_k: int = TOP_K,
) -> dict:
    """E9: do the top drivers name the mechanic the injected attack disturbs?

    A window agrees when at least one of its top-``top_k`` drivers belongs to
    its family's :data:`ATTACK_FEATURE_GROUPS` set. Returns the overall share
    and the share per family.
    """
    if len(explanations) != len(families):
        raise ValueError("explanations and families must be aligned")
    if not families:
        # the same schema as a populated result: one entry per family, undefined (NaN)
        return {"shap_attack_mechanic_agreement": float("nan"),
                "per_family": {family.value: float("nan") for family in config.AttackType}, "windows": 0}

    hits = {"overall": 0, "per_family": {family.value: [0, 0] for family in config.AttackType}}
    for drivers, family in zip(explanations, families):
        group = ATTACK_FEATURE_GROUPS[family]
        agreed = any(_base_name(driver["feature"]) in group for driver in drivers[:top_k])
        hits["overall"] += int(agreed)
        tallies = hits["per_family"][family.value]
        tallies[0] += int(agreed)
        tallies[1] += 1
    return {
        "shap_attack_mechanic_agreement": float(hits["overall"] / len(families)),
        "per_family": {
            family: (float(agreed / total) if total else float("nan")) for family, (agreed, total) in hits["per_family"].items()
        },
        "windows": int(len(families)),
    }
