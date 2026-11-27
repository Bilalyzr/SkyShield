"""Sliding-window kinematic features for aircraft tracks.

For every aircraft, consecutive messages are compared to derive kinematic
quantities: inter-arrival time, Haversine displacement, position-implied ground
speed and acceleration, turn rate, vertical rate change, and the agreement
between the reported track angle and the course over the ground. Fixed windows
of consecutive messages then turn these series into one tabular feature row
and one sequence tensor per window.

Transition-level rates are only computed where they are physically meaningful:

- across a gap longer than ``max_gap_s`` nothing is compared;
- transitions shorter than ``min_dt_s`` are not evaluated, because receiver
  timestamp jitter dominates them;
- turn rate is not evaluated below ``min_turn_speed_mps``, because the reported
  track angle of a slow or hovering aircraft is noise;
- a vertical rate derived from two altitudes is only used when the interval is
  at least ``min_implied_vertical_dt_s``, because altitude arrives in steps of
  25 ft.

Normalization is learned from the training split only and persisted with joblib.
"""

from __future__ import annotations

import argparse
import json
import platform
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.lib.stride_tricks import sliding_window_view
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_pipeline import config, geo, ingestion

WINDOW_STATS = ("mean", "std", "min", "max")

#: Per-message series aggregated over each window. The ``_max`` and ``_min``
#: columns of the last five are the inputs of the physics rule engine.
WINDOW_SERIES: tuple[str, ...] = (
    "altitude",
    "speed_mps",
    "vertical_rate_mps",
    "dt_s",
    "distance_m",
    "implied_speed_mps",
    "implied_accel_mps2",
    "along_accel_mps2",
    "cross_accel_mps2",
    "horizontal_accel_mps2",
    "abs_turn_rate_dps",
    "vertical_rate_delta_mps",
    "implied_vertical_rate_mps",
    "course_track_error_deg",
)

#: Per-message channels kept as a sequence for the deep detectors.
SEQUENCE_CHANNELS: tuple[str, ...] = (
    "altitude",
    "speed_mps",
    "vertical_rate_mps",
    "dt_s",
    "distance_m",
    "implied_speed_mps",
    "along_accel_mps2",
    "turn_rate_dps",
    "horizontal_accel_mps2",
)

WINDOW_FEATURES: tuple[str, ...] = tuple(
    f"{series}_{stat}" for series in WINDOW_SERIES for stat in WINDOW_STATS
)
IDENTIFIER_COLUMNS = ("icao24", "timestamp", "region", "data_source", "flight_date")
KINEMATIC_COLUMNS: tuple[str, ...] = (
    "dt_s",
    "distance_m",
    "implied_speed_mps",
    "course_deg",
    "course_track_error_deg",
    "speed_mps",
    "turn_rate_dps",
    "abs_turn_rate_dps",
    "along_accel_mps2",
    "cross_accel_mps2",
    "horizontal_accel_mps2",
    "implied_accel_mps2",
    "altitude_delta_m",
    "implied_vertical_rate_mps",
    "vertical_rate_mps",
    "vertical_rate_delta_mps",
    "segment",
)
TABULAR_FILE = "{split}_windows.parquet"
SEQUENCE_FILE = "{split}_sequences.npy"


@dataclass(frozen=True)
class WindowConfig:
    """How messages are grouped into windows, and which transitions are evaluated."""

    window_size: int = 30
    """Messages per window."""
    stride: int = 5
    """Messages between the starts of consecutive windows."""
    max_gap_s: float = 120.0
    """Messages further apart than this belong to different coverage segments. Windows never span segments."""
    min_dt_s: float = 0.4
    """Transitions shorter than this are not evaluated: receiver timestamp jitter dominates them."""
    min_turn_speed_mps: float = 30.0
    """Turn rate is only evaluated above this ground speed. Below it the reported track angle is noise."""
    min_implied_vertical_dt_s: float = 2.0
    """Altitude arrives in steps of 25 ft, so a vertical rate derived from two altitudes is only
    precise enough to judge once the interval averages several steps out."""

    def __post_init__(self) -> None:
        if self.window_size < 2 or self.stride < 1:
            raise ValueError("window_size must be at least 2 and stride at least 1")
        if min(self.max_gap_s, self.min_dt_s, self.min_turn_speed_mps, self.min_implied_vertical_dt_s) <= 0:
            raise ValueError("max_gap_s, min_dt_s, min_turn_speed_mps and min_implied_vertical_dt_s must be positive")


# ---------------------------------------------------------------------------
# Per-message kinematics
# ---------------------------------------------------------------------------


def add_kinematics(track: pd.DataFrame, window: WindowConfig = WindowConfig()) -> pd.DataFrame:
    """Sort a track by aircraft and time and derive one row of kinematics per message.

    Every column that compares two messages is NaN for the first message of an
    aircraft and for the first message after a gap. ``speed_mps`` and
    ``vertical_rate_mps`` hold the reported value there and are NaN only if it
    is missing too.
    """
    out = track.sort_values(["icao24", "timestamp"], kind="stable").reset_index(drop=True)
    if out.duplicated(["icao24", "timestamp"]).any():
        raise ValueError("duplicate (icao24, timestamp) rows; deduplicate the track first")
    if out["timestamp"].dt.tz is None:
        out["timestamp"] = out["timestamp"].dt.tz_localize("UTC")  # naive times are taken as UTC
    out["timestamp"] = out["timestamp"].astype("datetime64[ns, UTC]")

    same_aircraft = out["icao24"].eq(out["icao24"].shift(1))

    def lag(series: pd.Series) -> pd.Series:
        return series.shift(1).where(same_aircraft)

    dt = (out["timestamp"] - lag(out["timestamp"])).dt.total_seconds()
    same_segment = same_aircraft & (dt <= window.max_gap_s)
    evaluable = same_segment & (dt >= window.min_dt_s)

    latitude, longitude = out["latitude"], out["longitude"]
    prev_latitude, prev_longitude = lag(latitude), lag(longitude)
    distance = pd.Series(geo.haversine_m(prev_latitude, prev_longitude, latitude, longitude), index=out.index)
    implied_speed = (distance / dt).where(evaluable)
    course = pd.Series(
        geo.initial_bearing_deg(prev_latitude, prev_longitude, latitude, longitude), index=out.index
    ).where(same_segment)

    # Speed: the reported ground speed, or the position-implied one when it is missing.
    reported_speed = out["velocity"]
    prev_reported_speed = lag(reported_speed)
    speed = reported_speed.where(reported_speed.notna(), implied_speed)
    prev_speed = lag(speed)

    # Along-track acceleration needs two reported speeds: implied speeds are far too noisy to difference.
    both_reported = reported_speed.notna() & prev_reported_speed.notna()
    along = ((reported_speed - prev_reported_speed) / dt).where(evaluable & both_reported)

    turn_rate = (geo.wrap_degrees(out["heading"] - lag(out["heading"])) / dt).where(evaluable)
    fast_enough = (speed >= window.min_turn_speed_mps) & (prev_speed >= window.min_turn_speed_mps)
    turn_rate = turn_rate.where(fast_enough)
    abs_turn_rate = turn_rate.abs()
    cross = 0.5 * (speed + prev_speed) * abs_turn_rate * (np.pi / 180)

    # An unknown along-track component counts as zero, so the total never overstates the evidence.
    horizontal = np.hypot(along.fillna(0.0), cross.fillna(0.0)).where(along.notna() | cross.notna())

    altitude_delta = out["altitude"] - lag(out["altitude"])
    implied_vertical_rate = (altitude_delta / dt).where(evaluable)
    reported_vertical_rate = out["vertical_rate"]
    # The rules only fall back on the altitude-derived rate over a long enough interval.
    rule_grade = implied_vertical_rate.where(dt >= window.min_implied_vertical_dt_s)
    vertical_rate = reported_vertical_rate.where(reported_vertical_rate.notna(), rule_grade)

    derived = pd.DataFrame(
        {
            "dt_s": dt,
            "distance_m": distance,
            "implied_speed_mps": implied_speed,
            "course_deg": course,
            "course_track_error_deg": np.abs(geo.wrap_degrees(course - out["heading"])),
            "speed_mps": speed,
            "turn_rate_dps": turn_rate,
            "abs_turn_rate_dps": abs_turn_rate,
            "along_accel_mps2": along,
            "cross_accel_mps2": cross,
            "horizontal_accel_mps2": horizontal,
            "implied_accel_mps2": ((implied_speed - lag(implied_speed)) / dt).where(evaluable),
            "altitude_delta_m": altitude_delta.where(same_segment),
            "implied_vertical_rate_mps": implied_vertical_rate,
            "vertical_rate_mps": vertical_rate,
            "vertical_rate_delta_mps": (vertical_rate - lag(vertical_rate)).where(same_segment),
            "segment": ((~same_segment).groupby(out["icao24"], sort=False).cumsum() - 1).astype("int64"),
        },
        index=out.index,
    )
    return pd.concat([out, derived], axis=1)


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowDataset:
    """One tabular row and one sequence per window."""

    tabular: pd.DataFrame
    sequences: np.ndarray
    config: WindowConfig

    @property
    def feature_names(self) -> tuple[str, ...]:
        return WINDOW_FEATURES

    @property
    def channel_names(self) -> tuple[str, ...]:
        return SEQUENCE_CHANNELS

    def __len__(self) -> int:
        return len(self.tabular)


def _window_index(kinematics: pd.DataFrame, window: WindowConfig) -> np.ndarray:
    blocks = []
    for positions in kinematics.groupby(["icao24", "segment"], sort=False).indices.values():
        if len(positions) >= window.window_size:
            blocks.append(sliding_window_view(positions, window.window_size)[::window.stride])
    if not blocks:
        return np.empty((0, window.window_size), dtype="int64")
    return np.concatenate(blocks, axis=0)


def build_windows(track: pd.DataFrame, window: WindowConfig = WindowConfig()) -> WindowDataset:
    """Sliding windows over every coverage segment of every aircraft.

    Each window carries the identity and provenance of its last message and the
    mean, standard deviation, minimum and maximum of every series in
    ``WINDOW_SERIES``. A window is labelled with the strongest label of its
    messages, 0 when the source carries no labels.
    """
    kinematics = add_kinematics(track, window)
    index = _window_index(kinematics, window)

    identifiers = [column for column in IDENTIFIER_COLUMNS if column in kinematics.columns]
    tabular = kinematics.iloc[index[:, -1]][identifiers].reset_index(drop=True).copy()
    if config.LABEL_COLUMN in kinematics.columns:
        tabular[config.LABEL_COLUMN] = kinematics[config.LABEL_COLUMN].to_numpy()[index].max(axis=1)
    else:
        tabular[config.LABEL_COLUMN] = np.zeros(len(index), dtype="int64")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows yield NaN statistics
        for series in WINDOW_SERIES:
            block = kinematics[series].to_numpy(dtype="float64")[index]
            for stat, function in (
                ("mean", np.nanmean),
                ("min", np.nanmin),
                ("max", np.nanmax),
            ):
                tabular[f"{series}_{stat}"] = function(block, axis=1)
            tabular[f"{series}_std"] = np.nanstd(block, axis=1, ddof=1)

    channels = kinematics[list(SEQUENCE_CHANNELS)].to_numpy(dtype="float32")
    return WindowDataset(tabular, channels[index], window)


def save_windows(dataset: WindowDataset, directory: Path | str, split: str) -> None:
    """Write a split's window table and sequence tensor."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ingestion.write_parquet(dataset.tabular, directory / TABULAR_FILE.format(split=split))
    np.save(directory / SEQUENCE_FILE.format(split=split), dataset.sequences)


def load_windows(directory: Path | str, split: str, window: WindowConfig = WindowConfig()) -> WindowDataset:
    directory = Path(directory)
    tabular = pd.read_parquet(directory / TABULAR_FILE.format(split=split))
    sequences = np.load(directory / SEQUENCE_FILE.format(split=split))
    return WindowDataset(tabular, sequences, window)


# ---------------------------------------------------------------------------
# Normalization learned from the training split
# ---------------------------------------------------------------------------


def _as_rows(sequences: np.ndarray) -> np.ndarray:
    return sequences.reshape(-1, sequences.shape[-1])


@dataclass
class FeatureScaler:
    """Median imputation and standardisation, fitted on the training windows only."""

    tabular: Pipeline
    """Median imputation and standardisation over ``WINDOW_FEATURES``."""
    sequence: Pipeline
    """Median imputation and standardisation over every message and ``SEQUENCE_CHANNELS`` column."""
    feature_names: tuple[str, ...]
    channel_names: tuple[str, ...]
    fitted_rows: int
    library_versions: dict[str, str]

    @classmethod
    def fit(cls, train: WindowDataset) -> FeatureScaler:
        missing = [name for name in WINDOW_FEATURES if name not in train.tabular.columns]
        if missing:
            raise ValueError(f"training windows lack the features {missing}")
        # Statistics are computed in float64 whatever the tensor's dtype, so that
        # large values such as altitudes keep their precision.
        return cls(
            tabular=make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(
                train.tabular[list(WINDOW_FEATURES)]
            ),
            sequence=make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(
                _as_rows(train.sequences).astype("float64")
            ),
            feature_names=WINDOW_FEATURES,
            channel_names=train.channel_names,
            fitted_rows=len(train),
            library_versions={"scikit-learn": SKLEARN_VERSION, "numpy": np.__version__, "pandas": pd.__version__},
        )

    def transform_tabular(self, tabular: pd.DataFrame) -> np.ndarray:
        return self.tabular.transform(tabular[list(self.feature_names)])

    def transform_sequence(self, sequences: np.ndarray) -> np.ndarray:
        count, width, channels = sequences.shape
        scaled = self.sequence.transform(_as_rows(sequences).astype("float64"))
        return scaled.reshape(count, width, channels).astype("float32")

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path | str) -> FeatureScaler:
        scaler = joblib.load(path)
        if not isinstance(scaler, cls):
            raise TypeError(f"{path} does not hold a {cls.__name__}")
        return scaler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build sliding-window features from saved splits.")
    parser.add_argument("--splits", required=True, help="directory written by ml_pipeline.splits")
    parser.add_argument("--output", required=True, help="directory for the window tables and sequence tensors")
    parser.add_argument(
        "--scaler",
        help="joblib path for the scaler fitted on the training split "
        "(default: data/models/feature_scaler_<split directory name>.joblib)",
    )
    parser.add_argument("--window-size", type=int, default=WindowConfig.window_size)
    parser.add_argument("--stride", type=int, default=WindowConfig.stride)
    args = parser.parse_args(argv)

    window = WindowConfig(window_size=args.window_size, stride=args.stride)
    splits = Path(args.splits)
    output = Path(args.output)
    scaler_path = (
        Path(args.scaler) if args.scaler
        else config.DATA.models / f"feature_scaler_{splits.name}.joblib"
    )

    parts = {name: pd.read_parquet(splits / f"{name}.parquet") for name in (split.value for split in config.Split)}
    datasets = {name: build_windows(part, window) for name, part in parts.items()}
    scaler = FeatureScaler.fit(datasets[config.Split.TRAIN.value])
    scaler.save(scaler_path)
    for name, dataset in datasets.items():
        save_windows(dataset, output, name)

    manifest = {
        "banner": config.SAFETY_BANNER,
        "window": asdict(window),
        "splits": {name: {"windows": len(dataset), "features": len(WINDOW_FEATURES), "channels": len(SEQUENCE_CHANNELS)}
                   for name, dataset in datasets.items()},
        "scaler": {"path": str(scaler_path), "fitted_on": config.Split.TRAIN.value, "fitted_rows": scaler.fitted_rows},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit-learn": SKLEARN_VERSION, "pyarrow": pa.__version__},
    }
    (output / "features_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, dataset in datasets.items():
        print(f"{name:>5}: {len(dataset):,} windows x {len(WINDOW_FEATURES)} features")
    print(f"scaler fitted on {scaler.fitted_rows:,} training windows, saved to {scaler_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
