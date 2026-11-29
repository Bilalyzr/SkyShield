"""Central configuration for the SkyShield research prototype.

Single source of truth for everything the offline robustness lab and the
near-real-time serving pipeline must agree on: the ADS-B data contract,
provenance tags, split policy, reproducibility seeds, storage layout, API
paths and the E1-E9 experiment catalogue.

Importing this module has no side effects: no directory is created and no
random generator is seeded. Entry points call :func:`set_global_seeds` and
:meth:`DataLayout.create` explicitly.

SkyShield is a defensive research prototype. Everything it does is software
simulation over recorded or synthetic data. Nothing in this project transmits
on any radio frequency.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Project identity and safety
# ---------------------------------------------------------------------------

PROJECT_NAME = "SkyShield"
PROJECT_VERSION = "0.1.0"
#: Version of the Product Requirements Document this code implements.
PRD_VERSION = "1.1"

#: Fixed operational classification (PRD sections 2.1 and 4.2).
OPERATIONAL_STATUS = "non_operational_simulation_only"
#: Shown permanently in the console header and at the top of every export.
SAFETY_BANNER = "SkyShield Research Prototype — Non-Operational / Simulation Only"

# ---------------------------------------------------------------------------
# Runtime settings and storage layout
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime settings read from ``SKYSHIELD_*`` variables and an optional ``.env``.

    Environment variables take precedence over the ``.env`` file. Every field has
    a working default, so the application runs without either.
    """

    model_config = SettingsConfigDict(
        env_prefix="SKYSHIELD_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    data_dir: Path = PROJECT_ROOT / "data"
    reload: bool = False
    database_url: str | None = None

    @property
    def sqlalchemy_url(self) -> str:
        """SQLAlchemy URL of the alert store; ``skyshield.db`` inside the data directory by default."""
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'skyshield.db').as_posix()}"


settings = Settings()


@dataclass(frozen=True)
class DataLayout:
    """Where pipeline artifacts live on disk."""

    root: Path
    raw: Path
    processed: Path
    splits: Path
    experiments: Path
    models: Path
    artifacts: Path
    """Exported experiment results: ``experiment_metrics.json`` and plots."""

    @classmethod
    def under(cls, root: Path | str) -> DataLayout:
        """Build the layout rooted at ``root``."""
        root = Path(root)
        processed = root / "processed"
        return cls(
            root=root,
            raw=root / "raw",
            processed=processed,
            splits=processed / "splits",
            experiments=root / "experiments",
            models=root / "models",
            artifacts=root / "artifacts",
        )

    def directories(self) -> tuple[Path, ...]:
        """The directories the pipelines write to, in creation order."""
        return (self.raw, self.processed, self.splits, self.experiments, self.models, self.artifacts)

    def create(self) -> None:
        """Create every data directory, including its parents."""
        for directory in self.directories():
            directory.mkdir(parents=True, exist_ok=True)


#: Active layout, resolved from :data:`settings`.
DATA = DataLayout.under(settings.data_dir)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

DEFAULT_SEED = 42
#: Seeds cycled by the experiment runner so that every quantitative result is a
#: mean and standard deviation over repeated runs (PRD section 4.3).
EXPERIMENT_SEEDS: tuple[int, ...] = (42, 7, 123, 2024, 31415)


def set_global_seeds(seed: int = DEFAULT_SEED) -> None:
    """Seed every random generator used in the project.

    Covers Python's ``random``, NumPy and PyTorch (CPU and CUDA), and switches
    PyTorch to deterministic algorithms. scikit-learn has no global generator:
    every estimator and splitter must additionally be constructed with
    ``random_state=seed``.

    ``PYTHONHASHSEED`` only affects interpreters started after this call, so no
    output may depend on set or dict iteration order.
    """
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be in [0, 2**32), got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    # Required by deterministic CUDA algorithms on CUDA 10.2 and later.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    # Imported lazily so that tooling which only needs the data contract
    # does not pay for loading two large libraries.
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------------------
# ADS-B data contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateVectorField:
    """One column of the canonical ADS-B state-vector schema."""

    name: str
    dtype: str
    unit: str
    #: If False, a row without this value is kept as NaN rather than dropped.
    required: bool


#: Canonical state-vector schema (PRD section 3.2.1), always in SI units.
#: Ingestion casts every column to exactly these dtypes: pandas 3 infers other
#: datetime resolutions and string dtypes from the input if left to itself.
STATE_VECTOR_SCHEMA: tuple[StateVectorField, ...] = (
    StateVectorField("icao24", "str", "6 lowercase hex digits", required=True),
    StateVectorField("timestamp", "datetime64[ns, UTC]", "UTC datetime", required=True),
    StateVectorField("latitude", "float64", "degrees, WGS-84", required=True),
    StateVectorField("longitude", "float64", "degrees, WGS-84", required=True),
    StateVectorField("altitude", "float64", "metres, barometric", required=False),
    StateVectorField("velocity", "float64", "m/s, ground speed", required=False),
    StateVectorField("heading", "float64", "degrees true", required=False),
    StateVectorField("vertical_rate", "float64", "m/s, positive when climbing", required=False),
)

ADSB_COLUMNS: tuple[str, ...] = tuple(field.name for field in STATE_VECTOR_SCHEMA)

ICAO24_PATTERN = r"^[0-9a-f]{6}$"

#: Inclusive structural bounds enforced at ingestion. These are definitions, not
#: plausibility judgements: only coordinate ranges and the heading convention have
#: an unambiguous domain. Kinematic limits (speed, climb rate, acceleration, turn
#: rate, position jumps) deliberately do not appear here. Impossible motion must
#: survive ingestion so that the physics rule engine (F4) can flag it.
ADSB_VALUE_BOUNDS: dict[str, tuple[float, float]] = {
    "latitude": (-90.0, 90.0),
    "longitude": (-180.0, 180.0),
    "heading": (0.0, 360.0),
}

#: Source headers mapped onto canonical names when a file is loaded; the first
#: match wins. These cover OpenSky's live and historical exports (``lat``,
#: ``lon``, ``vertrate``, ``baroaltitude``) and the Mendeley ADS-B injection
#: dataset, which reuses them. Add the column names of other datasets here once
#: their files have been inspected.
ADSB_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "icao24": ("icao24",),
    "timestamp": ("timestamp", "time", "time_position", "lastposupdate"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "lng"),
    # barometric first: it is the reported altitude of the state-vector schema
    "altitude": ("altitude", "baro_altitude", "baroaltitude", "alt", "geo_altitude", "geoaltitude"),
    "velocity": ("velocity", "ground_speed"),
    "heading": ("heading", "true_track", "track"),
    "vertical_rate": ("vertical_rate", "vertrate", "vertical rate", "verticalrate", "vert_rate"),
}

#: Columns SkyShield adds to every record it stores or serves (PRD section 4.2).
DATA_SOURCE_COLUMN = "data_source"
REGION_COLUMN = "region"
LABEL_COLUMN = "label"
#: Attack family of an attacked row, one of `AttackType`; empty for benign rows.
ATTACK_TYPE_COLUMN = "attack_type"
#: UTC calendar date derived from ``timestamp``; partitions flights in time.
FLIGHT_DATE_COLUMN = "flight_date"


# ---------------------------------------------------------------------------
# Provenance and attack taxonomy
# ---------------------------------------------------------------------------


class DataSource(str, Enum):
    """Where a record's bytes came from."""

    REAL_RECORDED = "real_recorded"
    """Captured from real airspace or a public test battery."""
    SIMULATED_CLEAN = "simulated_clean"
    """Benign track produced by the synthetic flight generator."""
    SIMULATED_ATTACK = "simulated_attack"
    """Attack injected into a track by the software attack simulator (F6)."""
    ADVERSARIAL_PERTURBED = "adversarial_perturbed"
    """Sample crafted by the adversarial or poisoning lab (F7)."""

    @property
    def is_synthetic(self) -> bool:
        """True for every tag that was generated rather than recorded."""
        return self is not DataSource.REAL_RECORDED


class AttackType(str, Enum):
    """The four attack families simulated by SkyShield (F6)."""

    GHOST = "ghost"
    DRIFT = "drift"
    REPLAY = "replay"
    ICAO_SPOOFING = "icao_spoofing"


class TrackLabel(IntEnum):
    """Target label of a track window: zero is benign, positives are attack families."""

    CLEAN = 0
    GHOST = 1
    DRIFT = 2
    REPLAY = 3
    ICAO_SPOOFING = 4


# ---------------------------------------------------------------------------
# Geographic regions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """Axis-aligned bounding box used to label flights and to build region-level splits."""

    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def __post_init__(self) -> None:
        if not self.lat_min < self.lat_max or not self.lon_min < self.lon_max:
            raise ValueError(f"region {self.name!r} has an empty bounding box")

    @property
    def center(self) -> tuple[float, float]:
        """Centre of the box as a ``(latitude, longitude)`` pair."""
        return ((self.lat_min + self.lat_max) / 2, (self.lon_min + self.lon_max) / 2)

    def contains(self, latitude: float, longitude: float) -> bool:
        """Whether a point lies inside the box, edges included."""
        return self.lat_min <= latitude <= self.lat_max and self.lon_min <= longitude <= self.lon_max


#: Named, mutually disjoint regions. The sample generator flies routes inside
#: them and the splitter assigns real flights to them by position.
REGIONS: dict[str, Region] = {
    "london_tma": Region("london_tma", lat_min=50.5, lat_max=52.5, lon_min=-1.5, lon_max=1.0),
    "frankfurt": Region("frankfurt", lat_min=49.4, lat_max=51.4, lon_min=7.0, lon_max=10.5),
    "new_york": Region("new_york", lat_min=40.0, lat_max=41.8, lon_min=-75.0, lon_max=-72.8),
    "dubai": Region("dubai", lat_min=24.2, lat_max=26.2, lon_min=53.5, lon_max=56.5),
    "singapore": Region("singapore", lat_min=0.8, lat_max=2.8, lon_min=102.5, lon_max=105.0),
}

# ---------------------------------------------------------------------------
# Anti-leakage split policy
# ---------------------------------------------------------------------------


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


#: Share of flight groups assigned to each split. Groups are split, never rows.
SPLIT_FRACTIONS: dict[Split, float] = {Split.TRAIN: 0.70, Split.VAL: 0.15, Split.TEST: 0.15}


class SplitStrategy(str, Enum):
    """What must be disjoint between splits, beyond never separating a flight's rows."""

    FLIGHT = "flight"
    """In-domain: no aircraft appears in two splits; regions and days may."""
    CROSS_REGION = "cross_region"
    """E6: additionally, whole regions are held out."""
    CROSS_TIME = "cross_time"
    """E6: additionally, whole UTC calendar days are held out."""


#: Columns whose value sets must be pairwise disjoint across splits, per
#: strategy. The leakage tests assert this for every split manifest written.
SPLIT_EXCLUSIVE_KEYS: dict[SplitStrategy, tuple[str, ...]] = {
    SplitStrategy.FLIGHT: ("icao24",),
    SplitStrategy.CROSS_REGION: ("icao24", REGION_COLUMN),
    SplitStrategy.CROSS_TIME: ("icao24", FLIGHT_DATE_COLUMN),
}

# ---------------------------------------------------------------------------
# Serving, alerting and API contract
# ---------------------------------------------------------------------------

#: Hard budget for one per-track update on a laptop CPU (PRD section 4.2).
MAX_PER_UPDATE_LATENCY_S = 1.0
#: Design goal; the budget above is the limit experiment E8 enforces.
PER_UPDATE_LATENCY_TARGET_S = 0.25

RISK_SCORE_RANGE: tuple[float, float] = (0.0, 100.0)
#: Share of benign track windows that fusion may flag at the operating point (F8).
TARGET_FALSE_ALARM_RATE = 0.01

API_PREFIX = "/api/v1"
WS_STREAM_PATH = "/ws/stream/{session_id}"

# ---------------------------------------------------------------------------
# Evaluation plan (PRD section 4.3)
# ---------------------------------------------------------------------------

#: Poison rates swept by experiment E7.
POISON_RATES: tuple[float, ...] = (0.01, 0.05, 0.10)


@dataclass(frozen=True)
class Experiment:
    """One entry of the PRD evaluation plan."""

    id: str
    name: str
    research_question: str | None
    metrics: tuple[str, ...]


EXPERIMENTS: dict[str, Experiment] = {
    "E1": Experiment(
        "E1", "Baseline Comparison", None,
        (
            "precision",
            "recall",
            "macro_f1",
            "weighted_f1",
            "detection_rate",
            "false_alarm_rate",
            "roc_auc",
            "pr_auc",
        ),
    ),
    "E2": Experiment(
        "E2", "Attack-Type Breakdown", None,
        ("per_class_recall", "confusion_matrix"),
    ),
    "E3": Experiment(
        "E3", "Adaptive Adversary", "RQ1",
        ("clean_recall", "attacked_recall", "attack_success_rate"),
    ),
    "E4": Experiment(
        "E4", "Physics Layer Ablation", "RQ2",
        ("detection_recall", "false_alarm_rate"),
    ),
    "E5": Experiment(
        "E5", "Adversarial Training", "RQ3",
        ("robust_accuracy", "clean_accuracy", "training_wall_time_s"),
    ),
    "E6": Experiment(
        "E6", "Cross-Region / Time", "RQ4",
        ("f1", "pr_auc", "f1_drop", "pr_auc_drop"),
    ),
    "E7": Experiment(
        "E7", "Poisoning & Sanitization", "RQ5",
        ("detection_rate", "detection_rate_drop"),
    ),
    "E8": Experiment(
        "E8", "System Latency", None,
        ("per_update_latency_ms", "throughput_tracks_per_s", "peak_ram_mb", "cpu_utilization_percent"),
    ),
    "E9": Experiment(
        "E9", "Explanation Sanity", None,
        ("shap_attack_mechanic_agreement",),
    ),
}
