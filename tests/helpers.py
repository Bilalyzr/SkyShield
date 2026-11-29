"""Builders shared by several test layers: synthetic flights and stand-in files with the
published layouts of the real sources. Nothing here is a test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scripts import generate_sample_data as generator
from ml_pipeline import config, geo, ingestion


SEED = config.DEFAULT_SEED
START = "2026-03-02T12:00:00Z"
SPLIT_NAMES = [split.value for split in config.Split]


def straight_track(
    icao24: str = "4ca1b2",
    messages: int = 60,
    speed: float = 230.0,
    heading: float = 90.0,
    vertical_rate: float = 0.0,
    start: str = START,
    latitude: float = 51.0,
    longitude: float = -0.5,
    altitude: float = 10000.0,
) -> pd.DataFrame:
    """A noise-free flight with constant speed, track and altitude, one message per second."""
    rows = []
    for index in range(messages):
        rows.append(
            {
                "icao24": icao24,
                "timestamp": pd.Timestamp(start) + pd.Timedelta(seconds=index),
                "latitude": latitude,
                "longitude": longitude,
                "altitude": altitude,
                "velocity": speed,
                "heading": heading,
                "vertical_rate": vertical_rate,
                "region": "london_tma",
                "data_source": config.DataSource.SIMULATED_CLEAN.value,
            }
        )
        latitude, longitude = geo.destination_point(latitude, longitude, heading, speed)
    return pd.DataFrame(rows)


def turning_track(messages: int = 60, speed: float = 200.0, turn_rate: float = 2.0) -> pd.DataFrame:
    """A flight turning at a constant rate while keeping its speed."""
    rows, latitude, longitude, heading = [], 51.0, -0.5, 90.0
    for index in range(messages):
        rows.append(
            {
                "icao24": "4ca1b2",
                "timestamp": pd.Timestamp(START) + pd.Timedelta(seconds=index),
                "latitude": latitude,
                "longitude": longitude,
                "altitude": 10000.0,
                "velocity": speed,
                "heading": heading % 360.0,
                "vertical_rate": 0.0,
            }
        )
        latitude, longitude = geo.destination_point(latitude, longitude, heading, speed)
        heading += turn_rate
    return pd.DataFrame(rows)


def regular_frame() -> pd.DataFrame:
    """A deterministic stand-in for real data.

    One region dominates. Eight aircraft fly in two regions and one flies on
    every day, as real aircraft do. Region sizes are chosen so that the held-out
    strategies pick ``new_york`` and ``frankfurt`` for validation and test.
    """
    rows = []

    def flight(icao24: str, regions: list[str], day: int) -> None:
        start = pd.Timestamp("2026-05-04", tz="UTC") + pd.Timedelta(days=day, seconds=3600)
        for index, region in enumerate(regions):
            rows.append(
                {
                    "icao24": icao24,
                    "timestamp": start + pd.Timedelta(seconds=index),
                    "latitude": 51.0,
                    "longitude": 0.0,
                    "altitude": 10000.0,
                    "velocity": 230.0,
                    "heading": 90.0,
                    "vertical_rate": 0.0,
                    "data_source": config.DataSource.REAL_RECORDED.value,
                    "region": region,
                }
            )

    identity = 0x100000
    for day in range(6):
        for _ in range(7 if day < 4 else 6):
            identity += 1
            flight(f"{identity:06x}", ["dubai"] * 200, day)
    for region, messages in (("frankfurt", 200), ("london_tma", 240), ("new_york", 200), ("singapore", 240)):
        for day in range(6):
            for _ in range(4):
                identity += 1
                flight(f"{identity:06x}", [region] * messages, day)
    for day in range(8):
        identity += 1
        flight(f"{identity:06x}", ["frankfurt"] * 100 + ["dubai"] * 100, day % 6)
    identity += 1
    daily_aircraft = f"{identity:06x}"
    for day in range(6):
        flight(daily_aircraft, ["london_tma"] * 40, day)
    return ingestion.ingest(pd.DataFrame(rows)).frame


def small_settings(**overrides) -> generator.GeneratorConfig:
    settings = {"flights_per_cell": 1, "days": 3, "duplicate_rate": 0.0, "corruption_rate": 0.0}
    settings.update(overrides)
    return generator.GeneratorConfig(**settings)


def opensky_export(clean: pd.DataFrame) -> pd.DataFrame:
    """A state-vector export with the column names of OpenSky's historical database."""
    seconds = clean["timestamp"].astype("int64") // 10**9
    return pd.DataFrame({
        "time": seconds, "icao24": clean["icao24"], "lat": clean["latitude"], "lon": clean["longitude"],
        "velocity": clean["velocity"], "heading": clean["heading"], "vertrate": clean["vertical_rate"],
        "callsign": "ABC123", "onground": False, "alert": False, "spi": False, "squawk": "7700",
        "baroaltitude": clean["altitude"], "geoaltitude": clean["altitude"] + 60.0,
        "lastposupdate": seconds - 1, "lastcontact": seconds, "hour": 0,
    }).reset_index(drop=True)


def write_opensky(root: Path, clean: pd.DataFrame, name: str = "europe_hours.csv") -> Path:
    (root / "opensky").mkdir(parents=True, exist_ok=True)
    path = root / "opensky" / name
    opensky_export(clean).to_csv(path, index=False)
    return path


def write_mendeley(root: Path, identity: str, clean: pd.DataFrame) -> pd.DataFrame:
    """The Mendeley table: legitimate messages labelled 0, injected ones 1, 2 and 3.

    Path modification (1) and velocity drift (3) falsify the aircraft's own
    last 150 messages; the ghost (2) flies under another identity.
    """
    legit = opensky_export(clean[clean["icao24"] == identity])
    tail = legit.tail(150)
    table = pd.concat([
        legit.assign(Label=0), tail.head(20).assign(Label=np.nan),
        tail.assign(lat=tail["lat"] + 0.05, Label=1),
        tail.assign(icao24="c0ffee", lat=tail["lat"] + 0.03, Label=2),
        tail.assign(velocity=tail["velocity"] * 1.3, Label=3),
    ])
    table["RSS"], table["Doppler Shift"] = -70.0, 12.0
    (root / "mendeley").mkdir(parents=True, exist_ok=True)
    table.to_csv(root / "mendeley" / "adsb_injection.csv", index=False)
    return table


def messages_surviving(table: pd.DataFrame) -> int:
    """Rows left once ``time`` (whole seconds) has collapsed the sub-second ones."""
    return len(table.drop_duplicates(["icao24", "time"]))


def tracking_table(records: pd.DataFrame) -> pd.DataFrame:
    """A receiver's tracking-feature export: alias spellings and epoch microseconds."""
    part = records.rename(columns={
        "satellite_count": "num_sats", "cn0_db_hz_mean": "cn0_mean", "agc_units": "agc", "timestamp": "rx_time",
    })[["rx_time", "num_sats", "cn0_mean", "cn0_db_hz_min", "pseudorange_residual_m", "clock_bias_m",
        "clock_drift_mps", "position_innovation_m", "velocity_innovation_mps", "agc"]].copy()
    part["rx_time"] = part["rx_time"].astype("int64") // 1_000
    return part


def write_gnss_battery(root: Path, battery: str, gnss: pd.DataFrame, *, mixed: bool = True) -> None:
    """One file per scenario; every other scenario is spoofed from its second half on.

    ``mixed=False`` makes those scenarios spoofed from the first epoch instead.
    """
    (root / battery).mkdir(parents=True, exist_ok=True)
    for index, (_, track) in enumerate(gnss.groupby("icao24")):
        part = tracking_table(track.head(400))
        spoofed = np.zeros(len(part), dtype=bool)
        if index % 2 == 1:
            spoofed[0 if not mixed else len(part) // 2:] = True
        part["is_spoofed"] = spoofed.astype(int)
        part.to_csv(root / battery / f"scenario_{index:02d}.csv", index=False)


def _track(identity: str, start: pd.Timestamp, count: int) -> pd.DataFrame:
    frame = pd.DataFrame({
        "icao24": identity, "timestamp": start + pd.to_timedelta(np.arange(count), unit="s"),
        "latitude": 40.0 + np.arange(count) * 1e-4, "longitude": -74.0, "altitude": 10_000.0, "velocity": 220.0,
        "heading": 90.0, "vertical_rate": 0.0,
    })
    return ingestion.ingest(frame).frame

