"""Deterministic sample data generator.

Produces what the pipelines need to run before any external dataset is
available:

- ADS-B state vectors of airliners crossing the configured regions on several
  UTC days, with realistic flight profiles, sensor noise, broadcast
  quantisation, missing values, duplicated messages and a few corrupt rows;
- a GNSS tracking-feature record for every message, keyed by aircraft and
  timestamp, with an independent position estimate.

Every row is tagged ``simulated_clean``. The same seed always produces the
same data. The GNSS features are plausible stand-ins for tracking-loop
quantities, not recordings from TEXBAT or OAKBAT.

Run from the repository root::

    python -m scripts.generate_sample_data --output data/raw/sample
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.signal import lfilter

from ml_pipeline import config, geo
from ml_pipeline.physics import STANDARD_GRAVITY

ADSB_FILE = "adsb_tracks.parquet"
GNSS_FILE = "gnss_features.parquet"
MANIFEST_FILE = "generator_manifest.json"

KNOT_TO_MPS = 1852.0 / 3600.0
FOOT_TO_M = 0.3048
#: Barometric altitude is broadcast in steps of 25 ft.
ALTITUDE_STEP_M = 25 * FOOT_TO_M
#: Vertical rate is broadcast in steps of 64 ft/min.
VERTICAL_RATE_STEP_MPS = 64 * FOOT_TO_M / 60.0

MESSAGE_LOSS_PROBABILITY = 0.01
COVERAGE_GAP_PROBABILITY = 0.002
COVERAGE_GAP_RANGE_S = (5.0, 30.0)
MAX_MESSAGES_PER_FLIGHT = 2400
MAX_ALONG_TRACK_ACCELERATION = 1.2
VERTICAL_RESPONSE_TIME_S = 2.0

#: Flight profile and its share of the flights.
FLIGHT_PHASES = (("cruise", 0.6), ("climb", 0.2), ("descent", 0.2))

ADSB_COLUMNS = (
    "icao24", "timestamp", "latitude", "longitude", "altitude", "velocity",
    "heading", "vertical_rate", "region", "data_source",
)
GNSS_COLUMNS = (
    "icao24", "timestamp", "region", "data_source",
    "satellite_count", "cn0_db_hz_mean", "cn0_db_hz_min", "pseudorange_residual_m",
    "clock_bias_m", "clock_drift_mps", "position_innovation_m",
    "velocity_innovation_mps", "agc_units",
    "gnss_latitude", "gnss_longitude", "gnss_altitude_m",
)
CORRUPTIONS = ("invalid_icao24", "missing_timestamp", "missing_position", "position_out_of_range", "heading_out_of_range")


@dataclass(frozen=True)
class GeneratorConfig:
    """What and how much to generate."""

    seed: int = config.DEFAULT_SEED
    flights_per_cell: int = 5
    """Flights per region and day. The defaults yield about 150,000 ADS-B rows."""
    days: int = 6
    start_date: str = "2026-03-02"
    regions: tuple[str, ...] = tuple(config.REGIONS)
    duplicate_rate: float = 0.005
    """Share of rows repeated exactly, as several receivers deliver the same message."""
    corruption_rate: float = 0.0005
    """Share of rows damaged in one field."""


@dataclass(frozen=True)
class FlightPlan:
    icao24: str
    region: str
    box: config.Region
    start: pd.Timestamp
    phase: str
    start_latitude: float
    start_longitude: float
    heading: float
    cruise_altitude_m: float
    cruise_speed_mps: float
    message_period_s: float


@dataclass(frozen=True)
class SampleData:
    adsb: pd.DataFrame
    gnss: pd.DataFrame
    manifest: dict


class _Intervals:
    """Message inter-arrival times, drawn in blocks to keep the per-message loop cheap."""

    def __init__(self, generator: np.random.Generator, size: int = 4096):
        self._generator = generator
        self._size = size
        self._draws: list[np.ndarray] = []
        self._position = 0

    def next(self, mean_period_s: float) -> float:
        if self._position == 0:
            generator, size = self._generator, self._size
            self._draws = [
                generator.uniform(0.75, 1.25, size),
                generator.random(size),
                generator.random(size),
                generator.uniform(*COVERAGE_GAP_RANGE_S, size),
            ]
            self._position = size
        self._position -= 1
        position = self._position
        interval = mean_period_s * self._draws[0][position]
        if self._draws[1][position] < MESSAGE_LOSS_PROBABILITY:
            interval += mean_period_s  # one message lost
        if self._draws[2][position] < COVERAGE_GAP_PROBABILITY:
            interval += self._draws[3][position]  # receiver briefly loses coverage
        return float(interval)  # keep the per-message loop on fast Python floats


# ---------------------------------------------------------------------------
# Flight plans
# ---------------------------------------------------------------------------


def _new_identity(generator: np.random.Generator, used: set[str]) -> str:
    while True:
        icao24 = f"{int(generator.integers(0x100000, 0x800000)):06x}"
        if icao24 not in used:
            used.add(icao24)
            return icao24


def _plan_flight(generator: np.random.Generator, icao24: str, region_name: str, start: pd.Timestamp) -> FlightPlan:
    """A transit of the region box: enter near one edge, leave at another."""
    box = config.REGIONS[region_name]
    heading = float(generator.uniform(0.0, 360.0))
    radians = math.radians(heading)
    centre_latitude = math.radians((box.lat_min + box.lat_max) / 2)
    half_height = geo.EARTH_RADIUS_M * math.radians(box.lat_max - box.lat_min) / 2
    half_width = geo.EARTH_RADIUS_M * math.radians(box.lon_max - box.lon_min) / 2 * math.cos(centre_latitude)

    # Distance from the centre to the box edge along the heading, and the same backwards.
    forward = min(
        half_width / abs(math.sin(radians)) if math.sin(radians) else math.inf,
        half_height / abs(math.cos(radians)) if math.cos(radians) else math.inf,
    )
    # Start a little inside the entry edge rather than exactly on it.
    offset = -forward + generator.uniform(0.0, 0.15) * 2 * forward
    start_latitude = (box.lat_min + box.lat_max) / 2 + math.degrees(offset * math.cos(radians) / geo.EARTH_RADIUS_M)
    start_longitude = (box.lon_min + box.lon_max) / 2 + math.degrees(
        offset * math.sin(radians) / (geo.EARTH_RADIUS_M * math.cos(centre_latitude))
    )

    phase = FLIGHT_PHASES[int(generator.choice(len(FLIGHT_PHASES), p=[share for _, share in FLIGHT_PHASES]))][0]
    return FlightPlan(
        icao24=icao24,
        region=region_name,
        box=box,
        start=start,
        phase=phase,
        start_latitude=start_latitude,
        start_longitude=start_longitude,
        heading=heading,
        cruise_altitude_m=round(float(generator.uniform(8800.0, 11900.0)), -2),
        cruise_speed_mps=float(generator.uniform(215.0, 262.0)),
        message_period_s=float(generator.uniform(0.9, 1.1)),
    )


def _simulate(plan: FlightPlan, generator: np.random.Generator, intervals: _Intervals) -> dict[str, np.ndarray]:
    """Dead-reckon one flight along a great circle under a realistic profile.

    Coordinated turns follow ``turn rate = g · tan(bank) / speed``. Speed changes
    are limited in along-track acceleration and vertical rate follows its target
    with a first-order lag, as an aeroplane's does.
    """
    latitude, longitude, heading = plan.start_latitude, plan.start_longitude, plan.heading
    cruise_altitude, cruise_speed = plan.cruise_altitude_m, plan.cruise_speed_mps
    step = None

    if plan.phase == "climb":
        altitude = float(generator.uniform(1500.0, 4500.0))
        start_altitude, base_speed = altitude, 135.0
        vertical_target = float(generator.uniform(9.5, 14.5))
        speed = base_speed
    elif plan.phase == "descent":
        altitude, base_speed = plan.cruise_altitude_m, 150.0
        vertical_target = float(generator.uniform(9.5, 13.5))
        level_until = float(generator.uniform(60.0, 240.0))
        target_altitude = float(generator.uniform(900.0, 3000.0))
        speed = cruise_speed
    else:
        altitude = plan.cruise_altitude_m
        speed = cruise_speed
        amplitude, period = float(generator.uniform(3.0, 10.0)), float(generator.uniform(150.0, 400.0))
        offset = float(generator.uniform(0.0, 2 * math.pi))
        if generator.random() < 0.3:  # a step climb or descent to another level
            step_start = float(generator.uniform(60.0, 400.0))
            step = (step_start, step_start + float(generator.uniform(60.0, 150.0)),
                    float(generator.choice([-1.0, 1.0]) * generator.uniform(2.5, 5.0)))

    next_turn_at = float(generator.uniform(30.0, 200.0))

    time, vertical_rate = 0.0, 0.0
    turn_remaining, turn_direction, bank = 0.0, 1.0, 0.0
    records = [(0.0, latitude, longitude, altitude, speed, heading, vertical_rate)]

    while len(records) < MAX_MESSAGES_PER_FLIGHT:
        dt = intervals.next(plan.message_period_s)
        time += dt

        if turn_remaining > 0.0:
            rate = math.degrees(STANDARD_GRAVITY * math.tan(math.radians(bank)) / max(speed, 40.0))
            change = min(rate * dt, turn_remaining)
            heading = (heading + turn_direction * change) % 360.0
            turn_remaining -= change
        elif time >= next_turn_at:
            turn_remaining = float(generator.uniform(20.0, 150.0))
            turn_direction = 1.0 if generator.random() < 0.5 else -1.0
            bank = float(generator.uniform(12.0, 28.0))
            next_turn_at = time + 90.0 + generator.uniform(40.0, 300.0)

        if plan.phase == "climb":
            fraction = min(1.0, max(0.0, (altitude - start_altitude) / (cruise_altitude - start_altitude)))
            target_speed = base_speed + (cruise_speed - base_speed) * fraction
            target_vertical = vertical_target if altitude < cruise_altitude - 30.0 else 0.0
        elif plan.phase == "descent":
            fraction = min(1.0, max(0.0, (altitude - target_altitude) / (cruise_altitude - target_altitude)))
            target_speed = base_speed + (cruise_speed - base_speed) * fraction
            descending = time >= level_until and altitude > target_altitude + 30.0
            target_vertical = -vertical_target if descending else 0.0
        else:
            target_speed = cruise_speed + amplitude * math.sin(2 * math.pi * time / period + offset)
            target_vertical = step[2] if step and step[0] <= time < step[1] else 0.0

        speed += max(-MAX_ALONG_TRACK_ACCELERATION * dt, min(MAX_ALONG_TRACK_ACCELERATION * dt, target_speed - speed))
        vertical_rate += (target_vertical - vertical_rate) * (1.0 - math.exp(-dt / VERTICAL_RESPONSE_TIME_S))
        altitude += vertical_rate * dt

        latitude, longitude = geo.destination_point(latitude, longitude, heading, speed * dt)
        if not plan.box.contains(latitude, longitude):
            break  # left the region's coverage
        records.append((round(time, 3), latitude, longitude, altitude, speed, heading, vertical_rate))

    columns = ("elapsed_s", "latitude", "longitude", "altitude", "speed", "heading", "vertical_rate")
    return {name: np.asarray(values, dtype="float64") for name, values in zip(columns, zip(*records))}


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def _quantize(values: np.ndarray, step: float) -> np.ndarray:
    return np.round(np.round(values / step) * step, 6)


def _observe(plan: FlightPlan, truth: dict[str, np.ndarray], generator: np.random.Generator) -> pd.DataFrame:
    """What receivers report: the truth plus sensor noise, broadcast quantisation and dropouts."""
    count = len(truth["elapsed_s"])
    sigma_position = generator.uniform(5.0, 15.0)
    cos_latitude = np.cos(np.radians(truth["latitude"]))
    heading = np.round(np.mod(truth["heading"] + generator.normal(0.0, 0.4, count), 360.0), 2)
    observed = {
        "icao24": plan.icao24,
        "timestamp": plan.start + pd.to_timedelta(truth["elapsed_s"], unit="s"),
        "latitude": truth["latitude"] + np.degrees(generator.normal(0.0, sigma_position, count) / geo.EARTH_RADIUS_M),
        "longitude": truth["longitude"]
        + np.degrees(generator.normal(0.0, sigma_position, count) / (geo.EARTH_RADIUS_M * cos_latitude)),
        "altitude": _quantize(truth["altitude"] + generator.normal(0.0, 4.0, count), ALTITUDE_STEP_M),
        "velocity": _quantize(truth["speed"] + generator.normal(0.0, 0.3, count), KNOT_TO_MPS),
        "heading": np.where(heading >= 360.0, 0.0, heading),
        "vertical_rate": _quantize(truth["vertical_rate"] + generator.normal(0.0, 0.2, count), VERTICAL_RATE_STEP_MPS),
        "region": plan.region,
        "data_source": config.DataSource.SIMULATED_CLEAN.value,
    }

    dropout = generator.uniform(0.0, 0.02)
    for column in ("velocity", "heading", "vertical_rate"):
        observed[column][generator.random(count) < dropout] = np.nan
    observed["altitude"][generator.random(count) < dropout / 2.0] = np.nan
    return pd.DataFrame(observed)[list(ADSB_COLUMNS)]


def _autoregressive(generator: np.random.Generator, count: int, decay: float, sigma: float) -> np.ndarray:
    """A zero-mean autoregressive series of order one."""
    return lfilter([1.0], [1.0, -decay], generator.normal(0.0, sigma, count))


def _gnss_record(plan: FlightPlan, truth: dict[str, np.ndarray], generator: np.random.Generator) -> pd.DataFrame:
    """Tracking-loop features and an independent position estimate for every message."""
    return gnss_records(
        plan.icao24, plan.region, plan.start, truth["elapsed_s"],
        truth["latitude"], truth["longitude"], truth["altitude"], generator,
    )


def gnss_records(
    icao24: str,
    region: str,
    start: pd.Timestamp,
    elapsed_s: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    altitude: np.ndarray,
    generator: np.random.Generator,
) -> pd.DataFrame:
    """A simulated receiver's tracking-loop record for one track.

    Also gives flights of real datasets a GNSS twin (see
    ``ml_pipeline.datasets``): the features follow the receiver noise model
    below around whatever track is passed in. Every row is tagged
    ``simulated_clean``, whatever the track's own provenance.
    """
    count = len(elapsed_s)
    carrier_noise = generator.uniform(42.0, 46.0) + _autoregressive(generator, count, 0.95, 0.25)
    sigma_position = generator.uniform(3.0, 8.0)
    cos_latitude = np.cos(np.radians(latitude))
    drift = generator.uniform(-50.0, 50.0)
    return pd.DataFrame(
        {
            "icao24": icao24,
            "timestamp": start + pd.to_timedelta(elapsed_s, unit="s"),
            "region": region,
            "data_source": config.DataSource.SIMULATED_CLEAN.value,
            "satellite_count": np.clip(
                generator.integers(8, 15) + np.cumsum(generator.choice([-1, 0, 0, 0, 1], count)), 5, 16
            ).astype("int64"),
            "cn0_db_hz_mean": carrier_noise,
            "cn0_db_hz_min": carrier_noise - generator.uniform(6.0, 12.0) + _autoregressive(generator, count, 0.8, 0.3),
            "pseudorange_residual_m": np.abs(1.2 + _autoregressive(generator, count, 0.6, 0.6)),
            "clock_bias_m": generator.uniform(-3e5, 3e5) + drift * elapsed_s
            + np.cumsum(generator.normal(0.0, 20.0, count)),
            "clock_drift_mps": drift + _autoregressive(generator, count, 0.9, 3.0),
            "position_innovation_m": np.abs(generator.normal(0.0, 2.0, count)),
            "velocity_innovation_mps": np.abs(generator.normal(0.0, 0.08, count)),
            "agc_units": generator.uniform(22.0, 38.0) + _autoregressive(generator, count, 0.99, 0.15),
            "gnss_latitude": latitude + np.degrees(generator.normal(0.0, sigma_position, count) / geo.EARTH_RADIUS_M),
            "gnss_longitude": longitude
            + np.degrees(generator.normal(0.0, sigma_position, count) / (geo.EARTH_RADIUS_M * cos_latitude)),
            "gnss_altitude_m": altitude + generator.normal(0.0, 8.0, count),
        }
    )[list(GNSS_COLUMNS)]


# ---------------------------------------------------------------------------
# Imperfections of a real capture
# ---------------------------------------------------------------------------


def _sample_size(rows: int, rate: float) -> int:
    return int(round(rows * rate))


def _duplicate_rows(frame: pd.DataFrame, generator: np.random.Generator, rate: float) -> pd.DataFrame:
    """Repeat some rows exactly, as several receivers delivering one message do."""
    count = _sample_size(len(frame), rate)
    if count == 0:
        return frame
    repeats = frame.iloc[generator.choice(len(frame), size=count, replace=False)]
    return pd.concat([frame, repeats], ignore_index=True)


def _corrupt_rows(frame: pd.DataFrame, generator: np.random.Generator, rate: float) -> pd.DataFrame:
    """Damage one field of some rows, the way malformed packets arrive."""
    count = _sample_size(len(frame), rate)
    if count == 0:
        return frame
    corrupted = frame.copy()
    for position in generator.choice(len(corrupted), size=count, replace=False):
        mode = CORRUPTIONS[int(generator.integers(0, len(CORRUPTIONS)))]
        if mode == "invalid_icao24":
            corrupted.loc[position, "icao24"] = generator.choice(["12345", "ZZZZZZ", "12", "abcdef0"])
        elif mode == "missing_timestamp":
            corrupted.loc[position, "timestamp"] = pd.NaT
        elif mode == "missing_position":
            corrupted.loc[position, ["latitude", "longitude"]] = np.nan
        elif mode == "position_out_of_range":
            corrupted.loc[position, "latitude"] = 95.3
        else:
            corrupted.loc[position, "heading"] = 400.0
    return corrupted


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def generate(settings: GeneratorConfig = GeneratorConfig()) -> SampleData:
    """Generate the ADS-B tracks, the GNSS records and a manifest describing both."""
    unknown = sorted(set(settings.regions) - set(config.REGIONS))
    if unknown:
        raise ValueError(f"unknown regions {unknown}; choose from {sorted(config.REGIONS)}")

    generator = np.random.default_rng(settings.seed)
    used: set[str] = set()
    day_zero = pd.Timestamp(settings.start_date, tz="UTC")
    plans = []
    for day in range(settings.days):
        day_start = day_zero + pd.Timedelta(days=day)
        for region in settings.regions:
            for _ in range(settings.flights_per_cell):
                start = day_start + pd.Timedelta(seconds=int(generator.integers(0, 86400 - 7200)))
                plans.append(_plan_flight(generator, _new_identity(generator, used), region, start))

    flights, gnss_records = [], []
    for plan in plans:
        truth = _simulate(plan, generator, _Intervals(generator))
        flights.append(_observe(plan, truth, generator))
        gnss_records.append(_gnss_record(plan, truth, generator))

    generated = pd.concat(flights, ignore_index=True)
    duplicated = _duplicate_rows(generated, generator, settings.duplicate_rate)
    adsb = _corrupt_rows(duplicated, generator, settings.corruption_rate)
    gnss = pd.concat(gnss_records, ignore_index=True)

    manifest = {
        "banner": config.SAFETY_BANNER,
        "generator": "scripts.generate_sample_data",
        "settings": {**asdict(settings), "regions": list(settings.regions)},
        "data_source": config.DataSource.SIMULATED_CLEAN.value,
        "flights": len(plans),
        "adsb_rows": int(len(adsb)),
        "duplicate_rows": int(len(duplicated) - len(generated)),
        "corrupted_rows": int(_sample_size(len(duplicated), settings.corruption_rate)),
        "gnss_rows": int(len(gnss)),
        "messages_per_flight": {
            "min": int(min((len(flight) for flight in flights), default=0)),
            "mean": float(np.mean([len(flight) for flight in flights])) if flights else 0.0,
            "max": int(max((len(flight) for flight in flights), default=0)),
        },
        "adsb_columns": list(ADSB_COLUMNS),
        "gnss_columns": list(GNSS_COLUMNS),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__},
    }
    return SampleData(adsb, gnss, manifest)


def write(sample: SampleData, directory: Path | str) -> dict:
    """Write both Parquet files and the manifest; returns the manifest with file hashes."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"adsb": directory / ADSB_FILE, "gnss": directory / GNSS_FILE}
    sample.adsb.to_parquet(paths["adsb"], index=False)
    sample.gnss.to_parquet(paths["gnss"], index=False)

    manifest = dict(sample.manifest)
    manifest["files"] = {}
    for name, path in paths.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["files"][name] = {"path": path.name, "sha256": digest}
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic sample ADS-B and GNSS data.")
    parser.add_argument("--output", default=str(config.DATA.raw / "sample"), help="output directory")
    parser.add_argument("--seed", type=int, default=GeneratorConfig.seed)
    parser.add_argument("--flights-per-cell", type=int, default=GeneratorConfig.flights_per_cell)
    parser.add_argument("--days", type=int, default=GeneratorConfig.days)
    parser.add_argument("--start-date", default=GeneratorConfig.start_date)
    parser.add_argument("--regions", nargs="+", default=list(config.REGIONS), choices=list(config.REGIONS))
    parser.add_argument("--duplicate-rate", type=float, default=GeneratorConfig.duplicate_rate)
    parser.add_argument("--corruption-rate", type=float, default=GeneratorConfig.corruption_rate)
    args = parser.parse_args(argv)

    settings = GeneratorConfig(
        seed=args.seed, flights_per_cell=args.flights_per_cell, days=args.days, start_date=args.start_date,
        regions=tuple(args.regions), duplicate_rate=args.duplicate_rate, corruption_rate=args.corruption_rate,
    )
    manifest = write(generate(settings), args.output)
    print(f"{manifest['flights']} flights over {len(settings.regions)} regions and {settings.days} days")
    print(f"ADS-B: {manifest['adsb_rows']:,} rows, GNSS: {manifest['gnss_rows']:,} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
