"""GNSS spoofing detection and ADS-B/GNSS cross-source consistency.

Two capabilities (PRD F5 / subsystem 3B):

1. A spoofing classifier trained on tracking-loop features with
   **leave-one-scenario-out** cross-validation: each flight is a scenario, one
   scenario at a time is held out entirely, and the reported metrics aggregate
   over the folds. This mirrors the TEXBAT/OAKBAT protocol (leave-one-scenario-out)
   that the real batteries will use; until they arrive, spoofing scenarios are
   simulated from clean records by :func:`simulate_spoofing` (see its
   docstring for the signatures it applies). Simulated rows are tagged
   ``data_source="simulated_attack"`` and ``attack_type="gnss_spoofing"``
   (a GNSS family, outside the four ADS-B families of ``config.AttackType``).
2. :func:`cross_source_consistency`, which compares ADS-B reported positions
   with GNSS-derived positions message by message. A receiver under spoofing
   drifts away from the aircraft's true position, so the residual grows.

The classifier operates on the tracking features only; the consistency check
operates on positions only. They are independent evidence, fused later.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from ml_pipeline import config, geo

GNSS_SPOOFING = "gnss_spoofing"
IS_SPOOFED_COLUMN = "is_spoofed"

#: Tracking-loop features the classifier consumes (generator GNSS columns minus
#: keys, provenance and the independent position estimate).
GNSS_FEATURES: tuple[str, ...] = (
    "satellite_count",
    "cn0_db_hz_mean",
    "cn0_db_hz_min",
    "pseudorange_residual_m",
    "clock_bias_m",
    "clock_drift_mps",
    "position_innovation_m",
    "velocity_innovation_mps",
    "agc_units",
)

REQUIRED_COLUMNS = ("icao24", "timestamp", *GNSS_FEATURES)

#: Column names that may carry a GNSS-derived position. The generator writes
#: ``gnss_*``; position columns of external extracts are mapped here too.
POSITION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("gnss_latitude", "gnss_longitude"),
    ("latitude", "longitude"),
)


@dataclass(frozen=True)
class SpoofingSettings:
    """How many scenarios to spoof and which signatures to apply."""

    seed: int = config.DEFAULT_SEED
    scenario_column: str = "icao24"
    spoofed_scenario_fraction: float = 0.3
    """Share of scenarios that get a spoofing span; at least one, at least one left clean."""
    span_share: tuple[float, float] = (0.25, 0.5)
    """Spoofed messages as a share of a scenario's track, taken from the second half."""
    pull_km: tuple[float, float] = (2.0, 15.0)
    """Distance the reported position is pulled away from the truth by the end of a span."""
    altitude_pull_m: tuple[float, float] = (50.0, 300.0)
    power_gain_db: tuple[float, float] = (1.0, 3.0)
    """Elevated carrier power, the classic spoofing signature."""

    def __post_init__(self) -> None:
        if not 0.0 < self.spoofed_scenario_fraction < 1.0:
            raise ValueError("spoofed_scenario_fraction must be in (0, 1)")
        low, high = self.span_share
        if not 0.0 < low <= high <= 1.0:
            raise ValueError("span_share must be an increasing range in (0, 1]")
        for name in ("pull_km", "altitude_pull_m", "power_gain_db"):
            low, high = getattr(self, name)
            if not 0.0 < low <= high:
                raise ValueError(f"{name} must be an increasing (low, high) range above zero")


@dataclass(frozen=True)
class SpoofingScenario:
    icao24: str
    messages: int
    started_at: pd.Timestamp
    ended_at: pd.Timestamp
    bearing_deg: float
    pull_km: float
    power_gain_db: float

    def as_dict(self) -> dict:
        return {
            "icao24": self.icao24,
            "messages": int(self.messages),
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat(),
            "bearing_deg": round(self.bearing_deg, 1),
            "pull_km": round(self.pull_km, 2),
            "power_gain_db": round(self.power_gain_db, 2),
        }


@dataclass(frozen=True)
class SpoofingResult:
    frame: pd.DataFrame
    scenarios: tuple[SpoofingScenario, ...]
    manifest: dict


def simulate_spoofing(clean_gnss: pd.DataFrame, settings: SpoofingSettings | None = None) -> SpoofingResult:
    """Derive spoofed tracking records from clean ones.

    Applied signatures, ramped linearly over each spoofed span, following the
    published TEXBAT profiles in outline: the reported position and altitude
    drift away from the truth toward a spoofed point (receiver capture),
    carrier power and AGC rise slightly, pseudorange residuals first shrink
    (spoofed signals look clean) then grow, clock drift ramps, and the velocity
    innovation rises. ``satellite_count`` is left untouched, as a spoofed
    receiver still tracks the real satellites.

    The input is not modified. The returned frame carries every clean row (with
    ``is_spoofed=False``) and the spoofed span rows rewritten and tagged.
    """
    settings = settings if settings is not None else SpoofingSettings()
    missing = [column for column in REQUIRED_COLUMNS if column not in clean_gnss.columns]
    if missing:
        raise ValueError(f"clean GNSS frame lacks the columns {missing}")
    position_pair = next((pair for pair in POSITION_COLUMNS if pair[0] in clean_gnss.columns and pair[1] in clean_gnss.columns), None)
    if position_pair is None:
        raise ValueError(f"clean GNSS frame lacks a position column pair {POSITION_COLUMNS}")

    altitude_column = "gnss_altitude_m" if "gnss_altitude_m" in clean_gnss.columns else None
    latitude_column, longitude_column = position_pair
    frame = clean_gnss.reset_index(drop=True).copy()
    frame[IS_SPOOFED_COLUMN] = False
    if config.DATA_SOURCE_COLUMN not in frame:
        frame[config.DATA_SOURCE_COLUMN] = config.DataSource.SIMULATED_CLEAN.value

    rng = np.random.default_rng(settings.seed)
    scenarios = sorted(str(identity) for identity in frame[settings.scenario_column].dropna().unique())
    spoof_count = max(1, int(round(len(scenarios) * settings.spoofed_scenario_fraction)))
    if spoof_count >= len(scenarios):
        raise ValueError("at least one scenario must stay clean for the cross-validation folds")
    chosen = list(rng.choice(np.asarray(scenarios), size=spoof_count, replace=False))

    described: list[SpoofingScenario] = []
    for identity in chosen:
        rows = frame.loc[frame[settings.scenario_column].astype("str") == identity]
        rows = rows.sort_values("timestamp", kind="stable")
        count = len(rows)
        length = max(10, int(round(count * rng.uniform(*settings.span_share))))
        start = count // 2 + int(rng.integers(0, max(1, count // 2 - length + 1)))
        positions = rows.index[start : start + length]
        progress = np.arange(length, dtype="float64") / max(length - 1, 1)

        bearing = float(rng.uniform(0.0, 360.0))
        pull_km = float(rng.uniform(*settings.pull_km))
        altitude_pull = float(rng.uniform(*settings.altitude_pull_m))
        power_gain = float(rng.uniform(*settings.power_gain_db))
        clock_drift = float(rng.uniform(10.0, 50.0))
        clock_ramp = float(rng.uniform(0.5, 5.0))
        residual_extra = float(rng.uniform(0.5, 2.0))

        latitudes = rows[latitude_column].loc[positions].to_numpy(dtype="float64")
        longitudes = rows[longitude_column].loc[positions].to_numpy(dtype="float64")
        pulled = [geo.destination_point(lat, lon, bearing, pull_km * 1000.0 * step) for lat, lon, step in zip(latitudes, longitudes, progress)]
        frame.loc[positions, latitude_column] = [point[0] for point in pulled]
        frame.loc[positions, longitude_column] = [point[1] for point in pulled]
        if altitude_column is not None:
            frame.loc[positions, altitude_column] = (
                rows[altitude_column].loc[positions].to_numpy(dtype="float64") + altitude_pull * progress
            )
        frame.loc[positions, "cn0_db_hz_mean"] = (
            rows["cn0_db_hz_mean"].loc[positions].to_numpy(dtype="float64") + power_gain * progress
        )
        frame.loc[positions, "cn0_db_hz_min"] = (
            rows["cn0_db_hz_min"].loc[positions].to_numpy(dtype="float64") + 0.5 * power_gain * progress
        )
        frame.loc[positions, "agc_units"] = (
            rows["agc_units"].loc[positions].to_numpy(dtype="float64") + 0.5 * power_gain * progress
        )
        # The receiver's position solution is dragged away from its inertial
        # prediction, so the filter innovation grows with the pull. This is the
        # signature tracking-loop spoofing detectors key on.
        frame.loc[positions, "position_innovation_m"] = (
            rows["position_innovation_m"].loc[positions].to_numpy(dtype="float64") + pull_km * 1000.0 * progress
        )
        frame.loc[positions, "pseudorange_residual_m"] = (
            rows["pseudorange_residual_m"].loc[positions].to_numpy(dtype="float64") * (1.0 - 0.5 * progress)
            + (progress**2) * residual_extra
        )
        frame.loc[positions, "clock_drift_mps"] = (
            rows["clock_drift_mps"].loc[positions].to_numpy(dtype="float64") + clock_drift * progress
        )
        frame.loc[positions, "clock_bias_m"] = (
            rows["clock_bias_m"].loc[positions].to_numpy(dtype="float64") + np.cumsum(progress) * clock_ramp
        )
        frame.loc[positions, "velocity_innovation_mps"] = (
            rows["velocity_innovation_mps"].loc[positions].to_numpy(dtype="float64") * (1.0 + 2.0 * progress)
        )
        frame.loc[positions, IS_SPOOFED_COLUMN] = True
        described.append(
            SpoofingScenario(
                icao24=identity,
                messages=length,
                started_at=pd.Timestamp(rows["timestamp"].loc[positions[0]]),
                ended_at=pd.Timestamp(rows["timestamp"].loc[positions[-1]]),
                bearing_deg=bearing,
                pull_km=pull_km,
                power_gain_db=power_gain,
            )
        )

    if config.ATTACK_TYPE_COLUMN not in frame:
        frame[config.ATTACK_TYPE_COLUMN] = ""
    spoofed_rows = frame[IS_SPOOFED_COLUMN]
    frame.loc[spoofed_rows, config.DATA_SOURCE_COLUMN] = config.DataSource.SIMULATED_ATTACK.value
    frame.loc[spoofed_rows, config.ATTACK_TYPE_COLUMN] = GNSS_SPOOFING

    manifest = {
        "banner": config.SAFETY_BANNER,
        "simulator": "ml_pipeline.gnss_module.simulate_spoofing",
        "seed": int(settings.seed),
        "scenario_column": settings.scenario_column,
        "scenarios": [scenario.as_dict() for scenario in described],
        "spoofed_messages": int(spoofed_rows.sum()),
        "clean_messages": int((~spoofed_rows).sum()),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    return SpoofingResult(frame, tuple(described), manifest)


# ---------------------------------------------------------------------------
# Leave-one-scenario-out training
# ---------------------------------------------------------------------------


def normalized_features(
    records: pd.DataFrame, scenario_column: str, features: tuple[str, ...] = GNSS_FEATURES
) -> np.ndarray:
    """Tracking features centred on each scenario's own median.

    Receivers differ in their standing offsets (clock bias, AGC, carrier
    power), which mean nothing across scenarios and poison
    leave-one-scenario-out validation: an unseen scenario lands in the wrong
    region of feature space. Centring every scenario on its own baseline
    removes those confounds and keeps what a spoofing span changes *within*
    its own track.
    """
    missing = [name for name in features if name not in records.columns]
    if missing:
        raise ValueError(f"records lack the columns {missing}")
    values = records[list(features)].to_numpy(dtype="float64")
    groups = records[scenario_column].astype("str").to_numpy()
    centred = values.copy()
    for identity in np.unique(groups):
        mask = groups == identity
        centred[mask] = values[mask] - np.nanmedian(values[mask], axis=0)
    return centred


@dataclass(frozen=True)
class GnssSpoofingDetector:
    """A trained RandomForest plus the score threshold of its false-alarm budget."""

    estimator: RandomForestClassifier
    threshold: float
    features: tuple[str, ...]
    scenario_column: str
    seed: int
    meta: dict

    def scores(self, records: pd.DataFrame) -> np.ndarray:
        """Probability of spoofing for every record."""
        matrix = normalized_features(records, self.scenario_column, self.features)
        classes = list(self.estimator.classes_)
        probabilities = self.estimator.predict_proba(matrix)
        return probabilities[:, classes.index(True)]

    def predict(self, records: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        return self.scores(records) >= (self.threshold if threshold is None else threshold)

    def evaluate(self, records: pd.DataFrame) -> dict:
        """Detection metrics on records the detector never saw.

        The threshold is the detector's own, calibrated on its training
        battery's clean scenarios, so the false-alarm rate is out of sample —
        the honest number when a detector trained on one test battery is
        applied to another.
        """
        for column in (IS_SPOOFED_COLUMN, self.scenario_column, *self.features):
            if column not in records.columns:
                raise ValueError(f"records lack the column {column!r}")
        targets = records[IS_SPOOFED_COLUMN].astype("bool").to_numpy()
        return _fold_metrics(targets, self.scores(records), self.threshold)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path | str) -> GnssSpoofingDetector:
        detector = joblib.load(path)
        if not isinstance(detector, cls):
            raise TypeError(f"{path} does not hold a {cls.__name__}")
        return detector


@dataclass(frozen=True)
class LosoFold:
    scenario: str
    records: int
    spoofed_records: int
    metrics: dict | None
    """None when the fold's records carry only one class."""


@dataclass(frozen=True)
class LosoResult:
    folds: tuple[LosoFold, ...]
    aggregate: dict
    detector: GnssSpoofingDetector


def _calibration_threshold(scores: np.ndarray, target_far: float) -> float:
    """Score threshold keeping the false-alarm rate on clean data within ``target_far``.

    Tree probabilities tie in groups, so the threshold sits just above the
    k-th largest score: at most ``k`` clean records can reach it.
    """
    ordered = np.sort(np.asarray(scores, dtype="float64"))
    if len(ordered) == 0:
        raise ValueError("no clean scores to calibrate against")
    allowed = max(1, int(np.floor(target_far * len(ordered))))
    return float(np.nextafter(ordered[-allowed], np.inf))


def _fold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=bool)
    predicted = scores >= threshold
    both = len(np.unique(y_true)) == 2
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, scores)) if both else float("nan"),
        "recall": float(recall_score(y_true, predicted, zero_division=0)) if y_true.any() else float("nan"),
        "false_alarm_rate": float((predicted & ~y_true).sum() / (~y_true).sum()) if (~y_true).any() else float("nan"),
        "precision": float(precision_score(y_true, predicted, zero_division=0)) if y_true.any() else float("nan"),
        "f1": float(f1_score(y_true, predicted, zero_division=0)) if both else float("nan"),
        "threshold": float(threshold),
        "records": int(len(y_true)),
        "spoofed_records": int(y_true.sum()),
    }


def train_spoofing_detector(
    records: pd.DataFrame,
    *,
    seed: int = config.DEFAULT_SEED,
    n_estimators: int = 200,
    target_far: float = config.TARGET_FALSE_ALARM_RATE,
    scenario_column: str = "icao24",
) -> LosoResult:
    """Train with leave-one-scenario-out cross-validation, then on all data.

    ``records`` is the combined frame that :func:`simulate_spoofing` returns:
    clean and spoofed rows together, told apart by ``is_spoofed``. Every
    scenario is held out once; the fold's threshold is calibrated on the
    training folds' clean records so the reported false-alarm rate honours
    ``target_far`` out of sample. The returned detector is retrained on all
    records and meant for serving, while ``folds`` and ``aggregate`` carry the
    honest out-of-sample numbers.
    """
    for column in (*REQUIRED_COLUMNS, IS_SPOOFED_COLUMN):
        if column not in records.columns:
            raise ValueError(f"records must carry the column {column!r}; run simulate_spoofing first")

    targets = records[IS_SPOOFED_COLUMN].astype("bool").to_numpy()
    if not targets.any():
        raise ValueError("no spoofed records; run simulate_spoofing first")
    if not (~targets).any():
        raise ValueError("no clean records to calibrate the false-alarm threshold against")

    # Features are centred per scenario; standing receiver offsets mean
    # nothing across scenarios and would otherwise decide unseen folds.
    matrix = normalized_features(records, scenario_column)

    # A forest memorises the clean records it trains on, so their scores are
    # uselessly low for calibration. Clean scenarios held out of training
    # provide honest thresholds; up to two, and never all of them.
    rng = np.random.default_rng(seed)
    scenario_values = records[scenario_column].astype("str")
    scenario_spoofed = pd.Series(targets, index=records.index).groupby(scenario_values).any()
    clean_scenarios = sorted(scenario for scenario, spoofed in scenario_spoofed.items() if not spoofed)
    calibration = set(
        str(value)
        for value in rng.choice(
            np.asarray(clean_scenarios), size=min(2, len(clean_scenarios) - 1), replace=False
        )
    ) if len(clean_scenarios) >= 2 else set()
    in_calibration = scenario_values.isin(calibration).to_numpy()

    def _fit(train_mask: np.ndarray) -> tuple[RandomForestClassifier, float]:
        estimator = RandomForestClassifier(
            n_estimators=n_estimators, random_state=seed, n_jobs=-1, class_weight="balanced_subsample"
        ).fit(matrix[train_mask], targets[train_mask])
        scores_matrix = matrix[in_calibration if calibration else train_mask]
        clean_scores = estimator.predict_proba(scores_matrix[~(targets[in_calibration] if calibration else targets[train_mask])])[
            :, list(estimator.classes_).index(True)
        ]
        return estimator, _calibration_threshold(clean_scores, target_far)

    folds: list[LosoFold] = []
    for identity in sorted(str(value) for value in records[scenario_column].unique()):
        test_mask = (scenario_values == identity).to_numpy()
        train_mask = ~test_mask & ~in_calibration
        estimator, threshold = _fit(train_mask)
        test_scores = estimator.predict_proba(matrix[test_mask])[
            :, list(estimator.classes_).index(True)
        ]
        has_both = bool(targets[test_mask].any() and (~targets[test_mask]).any())
        folds.append(
            LosoFold(
                scenario=identity,
                records=int(test_mask.sum()),
                spoofed_records=int(targets[test_mask].sum()),
                metrics=_fold_metrics(targets[test_mask], test_scores, threshold) if has_both else None,
            )
        )

    train_mask = ~scenario_values.isin(calibration).to_numpy()
    estimator, threshold = _fit(train_mask)
    detector = GnssSpoofingDetector(
        estimator=estimator,
        threshold=threshold,
        features=GNSS_FEATURES,
        scenario_column=scenario_column,
        seed=int(seed),
        meta={
            "banner": config.SAFETY_BANNER,
            "protocol": "leave-one-scenario-out",
            "normalization": "per-scenario median centring",
            "scenario_column": scenario_column,
            "n_estimators": n_estimators,
            "target_far": target_far,
            "scenarios": int(records[scenario_column].nunique()),
            "calibration_scenarios": sorted(calibration),
            "records": int(len(records)),
            "spoofed_records": int(targets.sum()),
        },
    )

    evaluated = [fold.metrics for fold in folds if fold.metrics is not None]
    aggregate = {
        "evaluable_folds": len(evaluated),
        "total_folds": len(folds),
        "records": int(sum(fold.records for fold in folds)),
        "spoofed_records": int(sum(fold.spoofed_records for fold in folds)),
    }
    for key in ("roc_auc", "pr_auc", "recall", "false_alarm_rate", "precision", "f1"):
        values = [metrics[key] for metrics in evaluated if not np.isnan(metrics[key])]
        aggregate[f"mean_{key}"] = float(np.mean(values)) if values else float("nan")
    return LosoResult(tuple(folds), aggregate, detector)


# ---------------------------------------------------------------------------
# Cross-source consistency
# ---------------------------------------------------------------------------


def cross_source_consistency(
    adsb: pd.DataFrame, gnss: pd.DataFrame, *, max_residual_m: float = 1000.0
) -> pd.DataFrame:
    """Compare ADS-B reported positions with GNSS-derived positions per message.

    Rows are matched on ``(icao24, timestamp)``. The default ``max_residual_m``
    of 1 km absorbs the antenna offsets and altitude differences of real
    installations; calibrate it on clean paired data before relying on it.

    Returns one row per matched message with the horizontal and altitude
    residuals, a boolean ``consistent`` flag, and, when present, the GNSS
    record's ``is_spoofed`` and ``attack_type`` tags.
    """
    for column in ("icao24", "timestamp", "latitude", "longitude"):
        if column not in adsb.columns:
            raise ValueError(f"adsb frame lacks the column {column!r}")
    gnss_pair = next((pair for pair in POSITION_COLUMNS if pair[0] in gnss.columns and pair[1] in gnss.columns), None)
    if gnss_pair is None:
        raise ValueError(f"gnss frame lacks a position column pair {POSITION_COLUMNS}")
    left = adsb[["icao24", "timestamp", "latitude", "longitude", "altitude"]].copy()
    carried = [column for column in (IS_SPOOFED_COLUMN, config.ATTACK_TYPE_COLUMN) if column in gnss.columns]
    right = gnss[
        ["icao24", "timestamp", gnss_pair[0], gnss_pair[1]]
        + (["gnss_altitude_m"] if "gnss_altitude_m" in gnss.columns else [])
        + carried
    ].rename(columns={gnss_pair[0]: "gnss_latitude", gnss_pair[1]: "gnss_longitude"})
    merged = left.merge(right, on=["icao24", "timestamp"], how="inner").sort_values(
        ["icao24", "timestamp"], kind="stable"
    ).reset_index(drop=True)

    residual_h = geo.haversine_m(merged["latitude"], merged["longitude"], merged["gnss_latitude"], merged["gnss_longitude"])
    residual_alt = merged["altitude"] - merged["gnss_altitude_m"]
    out = pd.DataFrame(
        {
            "icao24": merged["icao24"],
            "timestamp": merged["timestamp"],
            "residual_h_m": residual_h,
            "residual_alt_m": residual_alt,
            "consistent": np.where(np.isnan(residual_h), False, residual_h <= max_residual_m),
        }
    )
    for column in carried:
        out[column] = merged[column]
    return out


def save_manifest(manifest: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
