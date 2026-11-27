"""Seed-reproducible software simulation of the four ADS-B attack families.

Every attack is injected into clean tracks on disk or in memory; nothing here
transmits anything. All attack rows carry ``data_source="simulated_attack"``,
an ``attack_type`` tag and an integer ``label`` (see ``config.TrackLabel``).
Benign rows keep their provenance tag and get ``label=0`` and an empty
``attack_type``.

===================================  ==============================================  ==========================
Family                               What a receiver sees                            Attack rows carry
===================================  ==============================================  ==========================
``ghost``                            A second aircraft shadowing a real flight on    A fresh `icao24` that
                                     a parallel track a few kilometres to the side,  exists nowhere else,
                                     physically consistent with its own reports      offsets in the manifest
``drift``                            A flight whose reported position slowly         The victim's own rows,
                                     walks away from its true trajectory while       positions rewritten in
                                     speed and heading stay plausible                place, drift profile
``replay``                           A track that rewinds: after its last real       The victim's identity,
                                     message it continues along a segment it flew    an earlier segment of
                                     earlier, so motion is discontinuous             the victim's track, new
                                                                                     later timestamps
``icao_spoofing``                    Two conflicting trajectories under one          The donor's identity,
                                     identity: the victim's path continues under     geometry from the victim,
                                     a donor's `icao24`                              anchored after the
                                                                                     donor's last message
===================================  ==============================================  ==========================

Attack segments are anchored so that they never collide with real rows on
`(icao24, timestamp)` — deduplication at ingestion must never silently swallow
an injected message. The same seed always produces the same attacks, and every
attack is described in the returned manifest with its parameters.

Rows are labeled per message. `ml_pipeline.features.build_windows` propagates
the strongest label of a window's messages, so windows that contain an attacked
message are labeled with that attack's family.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ml_pipeline import config, geo

ATTACK_TYPE_COLUMN = config.ATTACK_TYPE_COLUMN
LABEL_COLUMN = config.LABEL_COLUMN

#: Columns a clean frame must carry before attacks can be injected.
REQUIRED_COLUMNS = (*config.ADSB_COLUMNS, config.DATA_SOURCE_COLUMN)

#: Margin of messages a victim needs beyond the attack length itself.
VICTIM_MARGIN = 30


@dataclass(frozen=True)
class AttackSettings:
    """Which attacks to inject, how many, and how large.

    Lengths and distances are ranges the per-attack parameters are drawn from.
    """

    seed: int = config.DEFAULT_SEED
    families: tuple[config.AttackType, ...] = tuple(config.AttackType)
    attacks_per_family: int = 1
    min_track_messages: int = 300
    """Aircraft with fewer messages are not chosen as victims."""
    attack_messages: int = 120
    """Upper bound on the messages per attack; clamped to half a victim's track."""
    drift_km: tuple[float, float] = (3.0, 15.0)
    """Total position displacement of a drift attack."""
    ghost_offset_km: tuple[float, float] = (2.0, 12.0)
    """Lateral distance between the ghost and the victim it shadows."""
    ghost_altitude_offset_m: tuple[float, float] = (150.0, 600.0)
    spoof_offset_km: tuple[float, float] = (0.5, 4.0)
    """Lateral distance between the spoofed path and the victim's true path."""
    resume_gap_s: tuple[float, float] = (5.0, 30.0)
    """Silence between a track's real end and the replayed or spoofed continuation."""

    def __post_init__(self) -> None:
        if not self.families:
            raise ValueError("at least one attack family is required")
        if self.attacks_per_family < 1:
            raise ValueError("attacks_per_family must be at least 1")
        if self.attack_messages < 2:
            raise ValueError("attack_messages must be at least 2")
        if self.min_track_messages < 2 * self.attack_messages + VICTIM_MARGIN:
            raise ValueError("min_track_messages must leave room for the attack and a clean prefix")
        for name in ("drift_km", "ghost_offset_km", "ghost_altitude_offset_m", "spoof_offset_km", "resume_gap_s"):
            low, high = getattr(self, name)
            if not 0 < low <= high:
                raise ValueError(f"{name} must be an increasing (low, high) range above zero")


@dataclass(frozen=True)
class Attack:
    """One injected attack and the parameters that produced it."""

    family: config.AttackType
    icao24: str
    """Identity the attack rows carry. Differs from the victim for ghost and spoofing."""
    victim: str
    donor: str | None
    messages: int
    started_at: pd.Timestamp
    ended_at: pd.Timestamp
    parameters: dict

    def as_dict(self) -> dict:
        return {
            "family": self.family.value,
            "icao24": self.icao24,
            "victim": self.victim,
            "donor": self.donor,
            "messages": int(self.messages),
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat(),
            "parameters": self.parameters,
        }


@dataclass(frozen=True)
class AttackResult:
    """The combined frame (clean rows plus attacks) and a full description."""

    frame: pd.DataFrame
    attacks: tuple[Attack, ...]
    manifest: dict


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def simulate(clean: pd.DataFrame, settings: AttackSettings | None = None) -> AttackResult:
    """Inject the configured attacks into a clean frame.

    The input must be the validated output of ``ml_pipeline.ingestion.ingest``:
    attacks anchor their timestamps on the victims' real messages, and a frame
    with duplicate `(icao24, timestamp)` keys or missing positions would make
    injected rows collide or vanish at the next ingestion. The input frame is
    not modified. The returned frame contains every clean row unchanged (with
    ``label=0`` and an empty ``attack_type`` added), the rows the drift attacks
    rewrote, and every injected row. Pass the result through
    ``ml_pipeline.ingestion.ingest`` before building features.
    """
    settings = settings if settings is not None else AttackSettings()
    missing = [column for column in REQUIRED_COLUMNS if column not in clean.columns]
    if missing:
        raise ValueError(f"clean frame lacks the columns {missing}; ingest or generate it first")
    if clean.duplicated(["icao24", "timestamp"]).any():
        raise ValueError("clean frame has duplicate (icao24, timestamp) rows; ingest it first")
    if clean[["icao24", "timestamp", "latitude", "longitude"]].isna().any().any():
        raise ValueError("clean frame has rows without identity, timestamp or position; ingest it first")
    if config.LABEL_COLUMN in clean.columns and (clean[config.LABEL_COLUMN] != 0).any():
        raise ValueError("clean frame already carries attack labels")
    if ATTACK_TYPE_COLUMN in clean.columns and clean[ATTACK_TYPE_COLUMN].astype("str").replace("", pd.NA).notna().any():
        raise ValueError("clean frame already carries attack_type tags")

    frame = clean.reset_index(drop=True).copy()
    if config.LABEL_COLUMN not in frame:
        frame[config.LABEL_COLUMN] = 0
    if ATTACK_TYPE_COLUMN not in frame:
        frame[ATTACK_TYPE_COLUMN] = ""

    rng = np.random.default_rng(settings.seed)
    counts = frame.groupby("icao24", sort=True).size()
    needed = len(settings.families) * settings.attacks_per_family
    eligible = list(counts.index[counts >= settings.min_track_messages].sort_values())
    if len(eligible) < needed:
        raise ValueError(
            f"{needed} victims with at least {settings.min_track_messages} messages are needed, "
            f"but only {len(eligible)} aircraft qualify; lower min_track_messages or attack_messages"
        )
    victims = [str(identity) for identity in rng.choice(np.asarray(eligible), size=needed, replace=False)]

    used_identities = set(frame["icao24"].astype("str"))
    attacks: list[Attack] = []
    injected: list[pd.DataFrame] = []
    for position, family in enumerate(settings.families):
        for repeat in range(settings.attacks_per_family):
            victim = victims[position * settings.attacks_per_family + repeat]
            handler = {
                config.AttackType.GHOST: _ghost,
                config.AttackType.DRIFT: _drift,
                config.AttackType.REPLAY: _replay,
                config.AttackType.ICAO_SPOOFING: _spoof,
            }[family]
            rows, attack = handler(frame, victim, rng, settings, used_identities)
            attacks.append(attack)
            if rows is not None:
                injected.append(rows)

    if injected:
        frame = pd.concat([frame, pd.concat(injected, ignore_index=True)], ignore_index=True)

    manifest = {
        "banner": config.SAFETY_BANNER,
        "simulator": "ml_pipeline.attack_simulator",
        "seed": int(settings.seed),
        "settings": {
            "families": [family.value for family in settings.families],
            "attacks_per_family": settings.attacks_per_family,
            "attack_messages": settings.attack_messages,
            "min_track_messages": settings.min_track_messages,
            "drift_km": list(settings.drift_km),
            "ghost_offset_km": list(settings.ghost_offset_km),
            "ghost_altitude_offset_m": list(settings.ghost_altitude_offset_m),
            "spoof_offset_km": list(settings.spoof_offset_km),
            "resume_gap_s": list(settings.resume_gap_s),
        },
        "attacks": [attack.as_dict() for attack in attacks],
        "attacks_per_family": {
            family.value: sum(1 for attack in attacks if attack.family is family) for family in settings.families
        },
        "rows_injected": int(sum(len(rows) for rows in injected)) if injected else 0,
        "rows_modified": int(sum(attack.messages for attack in attacks if attack.family is config.AttackType.DRIFT)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    return AttackResult(frame, tuple(attacks), manifest)


# ---------------------------------------------------------------------------
# Per-family injection
# ---------------------------------------------------------------------------


def _track_rows(frame: pd.DataFrame, icao24: str) -> pd.DataFrame:
    """One aircraft's complete rows, sorted by time. Index labels match the frame's.

    Rows without a timestamp or position cannot anchor an attack (their
    timestamps would come out NaT and ingestion would silently drop them), so
    they are skipped here.
    """
    rows = frame.loc[
        (frame["icao24"].astype("str") == icao24)
        & frame["timestamp"].notna()
        & frame["latitude"].notna()
        & frame["longitude"].notna()
    ]
    return rows.sort_values("timestamp", kind="stable")


def _period_s(rows: pd.DataFrame) -> float:
    differences = rows["timestamp"].diff().dt.total_seconds().dropna()
    return float(differences.median()) if len(differences) else 1.0


def _filled(series: pd.Series, fallback: float) -> pd.Series:
    filled = series.ffill().bfill()
    if filled.isna().all():
        filled = pd.Series(fallback, index=series.index)
    return filled


def _clamp(settings: AttackSettings, track_length: int) -> int:
    return min(settings.attack_messages, max(2, track_length // 2))


def _fresh_identity(rng: np.random.Generator, used: set[str]) -> str:
    while True:
        identity = f"{int(rng.integers(0x100000, 0xC00000)):06x}"
        if identity not in used:
            used.add(identity)
            return identity


def _tag(rows: pd.DataFrame, family: config.AttackType) -> pd.DataFrame:
    rows[config.DATA_SOURCE_COLUMN] = config.DataSource.SIMULATED_ATTACK.value
    rows[ATTACK_TYPE_COLUMN] = family.value
    rows[LABEL_COLUMN] = int(config.TrackLabel[family.name])
    return rows


def _ghost(
    frame: pd.DataFrame, victim: str, rng: np.random.Generator, settings: AttackSettings, used: set[str]
) -> tuple[pd.DataFrame, Attack]:
    """A physically consistent shadow of the victim on a parallel track."""
    rows = _track_rows(frame, victim)
    count = _clamp(settings, len(rows))
    suffix = rows.tail(count)
    period = _period_s(rows)

    heading = _filled(suffix["heading"], 0.0).to_numpy(dtype="float64")
    velocity = _filled(suffix["velocity"], float(_filled(rows["velocity"], 230.0).median())).to_numpy(dtype="float64")
    lateral_bearing = float((heading[0] + rng.choice([-90.0, 90.0])) % 360.0)
    offset_m = float(rng.uniform(*settings.ghost_offset_km)) * 1000.0
    altitude_offset = float(rng.uniform(*settings.ghost_altitude_offset_m)) * float(rng.choice([-1.0, 1.0]))

    latitude, longitude = geo.destination_point(
        float(suffix["latitude"].iat[0]), float(suffix["longitude"].iat[0]), lateral_bearing, offset_m
    )
    stamps = suffix["timestamp"].tolist()
    altitudes = suffix["altitude"].to_numpy(dtype="float64") + altitude_offset
    identities = _fresh_identity(rng, used)
    payload = {
        "icao24": identities,
        "timestamp": stamps,
        "latitude": np.empty(count),
        "longitude": np.empty(count),
        "altitude": altitudes,
        "velocity": suffix["velocity"].to_numpy(),
        "heading": suffix["heading"].to_numpy(),
        "vertical_rate": suffix["vertical_rate"].to_numpy(),
        "region": suffix[config.REGION_COLUMN].to_numpy() if config.REGION_COLUMN in suffix else None,
    }
    for position in range(count):
        payload["latitude"][position] = latitude
        payload["longitude"][position] = longitude
        if position + 1 < count:
            latitude, longitude = geo.destination_point(latitude, longitude, heading[position], velocity[position] * period)
    rows_out = pd.DataFrame({key: value for key, value in payload.items() if value is not None})
    attack = Attack(
        family=config.AttackType.GHOST,
        icao24=identities,
        victim=victim,
        donor=None,
        messages=count,
        started_at=stamps[0],
        ended_at=stamps[-1],
        parameters={
            "lateral_offset_m": round(offset_m, 1),
            "lateral_bearing_deg": round(lateral_bearing, 1),
            "altitude_offset_m": round(altitude_offset, 1),
        },
    )
    return _tag(rows_out, config.AttackType.GHOST), attack


def _drift(
    frame: pd.DataFrame, victim: str, rng: np.random.Generator, settings: AttackSettings, used: set[str]
) -> tuple[None, Attack]:
    """Rewrite a suffix of the victim's own positions so the track slowly walks away."""
    rows = _track_rows(frame, victim)
    count = _clamp(settings, len(rows))
    positions = rows.index[-count:]
    started, ended = rows["timestamp"].iat[-count], rows["timestamp"].iat[-1]

    total_m = float(rng.uniform(*settings.drift_km)) * 1000.0
    bearing = float(rng.uniform(0.0, 360.0))
    exponent = float(rng.uniform(1.2, 2.2))
    displacement = total_m * (np.arange(1, count + 1) / count) ** exponent

    latitudes = rows["latitude"].loc[positions].to_numpy(dtype="float64")
    longitudes = rows["longitude"].loc[positions].to_numpy(dtype="float64")
    moved_lat, moved_lon = zip(
        *(geo.destination_point(lat, lon, bearing, distance) for lat, lon, distance in zip(latitudes, longitudes, displacement))
    )
    frame.loc[positions, "latitude"] = moved_lat
    frame.loc[positions, "longitude"] = moved_lon
    # The victim's own rows are now the attack; they carry the full provenance.
    frame.loc[positions, config.DATA_SOURCE_COLUMN] = config.DataSource.SIMULATED_ATTACK.value
    frame.loc[positions, ATTACK_TYPE_COLUMN] = config.AttackType.DRIFT.value
    frame.loc[positions, LABEL_COLUMN] = int(config.TrackLabel.DRIFT)

    attack = Attack(
        family=config.AttackType.DRIFT,
        icao24=victim,
        victim=victim,
        donor=None,
        messages=count,
        started_at=started,
        ended_at=ended,
        parameters={
            "total_drift_m": round(total_m, 1),
            "bearing_deg": round(bearing, 1),
            "exponent": round(exponent, 3),
            "end_drift_m": round(float(displacement[-1]), 1),
        },
    )
    return None, attack


def _anchored_timestamps(anchor: pd.Timestamp, stamps: pd.Series, period: float) -> pd.Series:
    """Timestamps continuing ``anchor`` with the cadence the source rows had."""
    differences = stamps.diff().dt.total_seconds().to_numpy()[1:]
    offsets = np.concatenate([[period], differences])
    steps = np.cumsum(offsets) - offsets[0]
    return anchor + pd.to_timedelta(steps, unit="s")


def _replay(
    frame: pd.DataFrame, victim: str, rng: np.random.Generator, settings: AttackSettings, used: set[str]
) -> tuple[pd.DataFrame, Attack]:
    """Re-emission of the victim's own earlier segment as a later continuation."""
    rows = _track_rows(frame, victim)
    count = _clamp(settings, len(rows))
    start = int(rng.integers(0, len(rows) - 2 * count + 1))
    segment = rows.iloc[start : start + count]
    period = _period_s(rows)
    anchor = rows["timestamp"].iat[-1] + pd.Timedelta(seconds=float(rng.uniform(*settings.resume_gap_s)))

    rows_out = segment.copy()
    rows_out["timestamp"] = _anchored_timestamps(anchor, segment["timestamp"], period).to_numpy()
    attack = Attack(
        family=config.AttackType.REPLAY,
        icao24=victim,
        victim=victim,
        donor=None,
        messages=count,
        started_at=rows_out["timestamp"].iat[0],
        ended_at=rows_out["timestamp"].iat[-1],
        parameters={
            "replayed_from": segment["timestamp"].iat[0].isoformat(),
            "replayed_to": segment["timestamp"].iat[-1].isoformat(),
            "resume_gap_s": round((rows_out["timestamp"].iat[0] - rows["timestamp"].iat[-1]).total_seconds(), 1),
        },
    )
    return _tag(rows_out, config.AttackType.REPLAY), attack


def _spoof(
    frame: pd.DataFrame, victim: str, rng: np.random.Generator, settings: AttackSettings, used: set[str]
) -> tuple[pd.DataFrame, Attack]:
    """The victim's path continues under a donor's identity."""
    rows = _track_rows(frame, victim)
    count = _clamp(settings, len(rows))
    suffix = rows.tail(count)
    period = _period_s(rows)

    # A donor must be a syntactically valid identity: an invalid one would be
    # dropped at ingestion and the attack would silently vanish.
    identities = frame["icao24"].astype("str")
    valid = identities.str.fullmatch(config.ICAO24_PATTERN).fillna(False)
    others = sorted(set(identities[valid].unique()) - {victim})
    if not others:
        raise ValueError("no valid donor identity available for ICAO spoofing")
    donor = others[int(rng.integers(0, len(others)))]
    donor_end = frame.loc[frame["icao24"].astype("str") == donor, "timestamp"].max()
    anchor = donor_end + pd.Timedelta(seconds=float(rng.uniform(*settings.resume_gap_s)))

    heading = _filled(suffix["heading"], 0.0).to_numpy(dtype="float64")
    velocity = _filled(suffix["velocity"], float(_filled(rows["velocity"], 230.0).median())).to_numpy(dtype="float64")
    bearing = float(rng.uniform(0.0, 360.0))
    offset_m = float(rng.uniform(*settings.spoof_offset_km)) * 1000.0
    latitude, longitude = geo.destination_point(
        float(suffix["latitude"].iat[0]), float(suffix["longitude"].iat[0]), bearing, offset_m
    )
    stamps = _anchored_timestamps(anchor, suffix["timestamp"], period).to_numpy()
    altitudes = suffix["altitude"].to_numpy(dtype="float64")
    payload = {
        "icao24": donor,
        "timestamp": stamps,
        "latitude": np.empty(count),
        "longitude": np.empty(count),
        "altitude": altitudes,
        "velocity": suffix["velocity"].to_numpy(),
        "heading": suffix["heading"].to_numpy(),
        "vertical_rate": suffix["vertical_rate"].to_numpy(),
        "region": suffix[config.REGION_COLUMN].to_numpy() if config.REGION_COLUMN in suffix else None,
    }
    for position in range(count):
        payload["latitude"][position] = latitude
        payload["longitude"][position] = longitude
        if position + 1 < count:
            latitude, longitude = geo.destination_point(latitude, longitude, heading[position], velocity[position] * period)
    rows_out = pd.DataFrame({key: value for key, value in payload.items() if value is not None})
    attack = Attack(
        family=config.AttackType.ICAO_SPOOFING,
        icao24=donor,
        victim=victim,
        donor=donor,
        messages=count,
        started_at=pd.Timestamp(stamps[0]),
        ended_at=pd.Timestamp(stamps[-1]),
        parameters={
            "lateral_offset_m": round(offset_m, 1),
            "offset_bearing_deg": round(bearing, 1),
            "resume_gap_s": round((pd.Timestamp(stamps[0]) - donor_end).total_seconds(), 1),
        },
    )
    return _tag(rows_out, config.AttackType.ICAO_SPOOFING), attack


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------


def attacked_identities(result: AttackResult) -> set[str]:
    """Every `icao24` that carries at least one attack row."""
    return {attack.icao24 for attack in result.attacks}


def summary(manifest: dict) -> str:
    """One line per family for console output."""
    lines = []
    for attack in manifest["attacks"]:
        parameters = ", ".join(f"{key}={value}" for key, value in attack["parameters"].items())
        lines.append(f"{attack['family']:>13} {attack['icao24']} <- {attack['victim']}: {attack['messages']} rows ({parameters})")
    return "\n".join(lines)


def save_manifest(manifest: dict, path: Path | str) -> None:
    """Write the manifest next to the data it describes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
