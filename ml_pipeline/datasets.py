"""Real datasets: where their files go, how they are imported, what was imported.

PRD section 6.1 names four real sources. SkyShield fetches none of them
itself — each has its own access procedure (OpenSky's historical database is
application-reviewed, OAKBAT is distributed by Oak Ridge) — so the operator
downloads the files and drops them into ``data/raw``::

    data/raw/
    ├── sample/      the deterministic bootstrap sample (generated, never real)
    ├── opensky/     state vectors exported from OpenSky's historical database
    ├── mendeley/    the ADS-B Message Injection Attacks Dataset (DOI 10.17632/6fhw732ccz.1)
    ├── texbat/      per-epoch tracking features extracted from TEXBAT recordings
    └── oakbat/      the same for OAKBAT

Files are CSV, JSON (an OpenSky ``states`` document) or Parquet. Nothing here
decodes radio signals: TEXBAT and OAKBAT are consumed as tracking-loop
features, as the PRD requires.

Provenance is never inferred from the folder alone. Rows of a real capture are
tagged ``real_recorded``; rows a dataset's authors injected are tagged
``simulated_attack`` whatever their file says, because they are simulations.
Every imported file is hashed and every import is summarised, so an experiment
export states exactly which bytes produced it.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ml_pipeline import config, features, gnss_module, ingestion

OPENSKY, MENDELEY, TEXBAT, OAKBAT = "opensky", "mendeley", "texbat", "oakbat"
ADSB_SOURCES: tuple[str, ...] = (OPENSKY, MENDELEY)
GNSS_SOURCES: tuple[str, ...] = (TEXBAT, OAKBAT)
SOURCES: tuple[str, ...] = (*ADSB_SOURCES, *GNSS_SOURCES)
SUFFIXES: tuple[str, ...] = (".csv", ".json", ".parquet", ".pq")

SOURCE_TITLES: dict[str, str] = {
    OPENSKY: "OpenSky Network state vectors",
    MENDELEY: "ADS-B Message Injection Attacks Dataset (Mendeley Data, DOI 10.17632/6fhw732ccz.1)",
    TEXBAT: "TEXBAT tracking-feature extract",
    OAKBAT: "OAKBAT tracking-feature extract",
}

#: Attack labels of the Mendeley dataset and the SkyShield family each maps to.
#: Its legitimate messages are labelled 0; injected ones 1 (path modification),
#: 2 (ghost aircraft injection) and 3 (velocity drift). A path that is modified
#: segment by segment is a position drift. Velocity drift has no SkyShield
#: family — the four families differ in *what* is falsified, not how — so those
#: rows are left out and counted rather than filed under a wrong label.
MENDELEY_LABELS: dict[int, config.AttackType | None] = {
    1: config.AttackType.DRIFT,
    2: config.AttackType.GHOST,
    3: None,
}

#: Headers a file may use for its numeric attack label, and for a family name.
LABEL_HEADERS: tuple[str, ...] = ("label", "attack_label", "class")
FAMILY_HEADERS: tuple[str, ...] = ("attack_type", "attack_family", "family")

#: Column names a tracking-feature table may use instead of the canonical ones
#: of :data:`gnss_module.GNSS_FEATURES` (matched case-insensitively, first hit
#: wins). A file without a ``scenario`` column is one scenario, named after the
#: file. ``is_spoofed`` marks the spoofed epochs and is required.
GNSS_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "scenario": ("scenario", "scenario_name", "data_set", "dataset", "recording"),
    "is_spoofed": ("is_spoofed", "spoofed", "label", "is_attack"),
    "timestamp": ("timestamp", "time", "epoch", "rx_time", "tow_s", "t"),
    "satellite_count": ("satellite_count", "num_sats", "n_sats", "num_satellites", "satellites", "nsat", "sv_count"),
    "cn0_db_hz_mean": ("cn0_db_hz_mean", "cn0_mean", "cno_mean", "mean_cn0", "cn0_dbhz_mean"),
    "cn0_db_hz_min": ("cn0_db_hz_min", "cn0_min", "cno_min", "min_cn0", "cn0_dbhz_min"),
    "pseudorange_residual_m": ("pseudorange_residual_m", "pseudorange_residual", "pr_residual_m"),
    "clock_bias_m": ("clock_bias_m", "clock_bias", "clk_bias_m", "receiver_clock_bias_m"),
    "clock_drift_mps": ("clock_drift_mps", "clock_drift", "clk_drift_mps"),
    "position_innovation_m": ("position_innovation_m", "position_innovation", "pos_innovation_m"),
    "velocity_innovation_mps": ("velocity_innovation_mps", "velocity_innovation", "vel_innovation_mps"),
    "agc_units": ("agc_units", "agc", "agc_gain", "gain"),
}

FAMILY_NAMES = {family.value: family for family in config.AttackType}


# ---------------------------------------------------------------------------
# Finding the files
# ---------------------------------------------------------------------------


def sha256_of(path: Path | str) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SourceFile:
    """One imported file: where it came from and exactly which bytes it holds."""

    source: str
    path: Path
    sha256: str
    size_bytes: int

    def as_dict(self) -> dict:
        return {"source": self.source, "file": self.path.name, "sha256": self.sha256, "bytes": self.size_bytes}


@dataclass(frozen=True)
class Inventory:
    """Every supported file found under the source folders of ``root``."""

    root: Path
    files: tuple[SourceFile, ...]

    def of(self, *sources: str) -> tuple[SourceFile, ...]:
        """The files of the given sources, in file-name order."""
        return tuple(item for item in self.files if item.source in sources)

    @property
    def is_empty(self) -> bool:
        return not self.files

    def as_dict(self) -> dict:
        return {"root": str(self.root), "files": [item.as_dict() for item in self.files]}


def discover(root: Path | str | None = None) -> Inventory:
    """List the real-data files under ``root`` (``data/raw`` by default).

    Only files with a supported suffix count; hidden files and readmes are
    skipped. A file's folder decides its source, so a misfiled dataset is the
    one mistake this cannot detect: check the import report's row counts.
    """
    root = Path(root) if root is not None else config.DATA.raw
    found: list[SourceFile] = []
    for source in SOURCES:
        folder = root / source
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUFFIXES:
                continue
            if path.name.startswith(".") or path.stem.lower().startswith(("readme", "license", "citation")):
                continue
            found.append(SourceFile(source, path, sha256_of(path), path.stat().st_size))
    return Inventory(root, tuple(found))


# ---------------------------------------------------------------------------
# ADS-B state vectors: OpenSky exports and the Mendeley dataset
# ---------------------------------------------------------------------------


def empty_adsb() -> pd.DataFrame:
    """An ingested frame with no rows, for a source folder that is empty."""
    return pd.DataFrame(
        {
            "icao24": pd.Series(dtype="str"),
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "latitude": pd.Series(dtype="float64"),
            "longitude": pd.Series(dtype="float64"),
            "altitude": pd.Series(dtype="float64"),
            "velocity": pd.Series(dtype="float64"),
            "heading": pd.Series(dtype="float64"),
            "vertical_rate": pd.Series(dtype="float64"),
            config.DATA_SOURCE_COLUMN: pd.Series(dtype="str"),
            config.REGION_COLUMN: pd.Series(dtype="str"),
            config.FLIGHT_DATE_COLUMN: pd.Series(dtype="str"),
            config.LABEL_COLUMN: pd.Series(dtype="int64"),
            config.ATTACK_TYPE_COLUMN: pd.Series(dtype="str"),
        }
    )


@dataclass(frozen=True)
class AdsBImport:
    """A real capture split into what was recorded and what its authors injected."""

    clean: pd.DataFrame
    """Recorded flights, tagged ``real_recorded``, labelled 0: the victims."""
    attacked: pd.DataFrame
    """Rows the dataset's authors injected, tagged ``simulated_attack``."""
    report: dict


def load_adsb(
    files: Sequence[SourceFile], label_map: Mapping[int, config.AttackType | None] | None = None
) -> AdsBImport:
    """Ingest state-vector files into recorded flights and injected attack rows.

    A file without an attack label is a plain capture: every row is recorded.
    With a numeric label column, 0 (or a blank) is legitimate and the other
    values are read through ``label_map`` (default :data:`MENDELEY_LABELS`);
    with a family column, the values are SkyShield family names. An attack
    whose family is unknown or has no SkyShield counterpart is left out and
    counted, never relabelled.

    Recorded and injected rows are ingested separately, so no injected row is
    lost to the deduplication that protects recorded ones; an injected row then
    takes the place of the recorded message it falsifies (see
    :func:`_supersede`), and the count of replaced rows is reported.
    """
    mapping = dict(MENDELEY_LABELS if label_map is None else label_map)
    clean_parts, attack_parts, entries = [], [], []
    for item in files:
        raw = ingestion.load_file(item.path)
        raw.columns = [str(column).strip() for column in raw.columns]
        by_lower = {column.lower(): column for column in raw.columns}
        label_header = next((by_lower[name] for name in LABEL_HEADERS if name in by_lower), None)
        family_header = next((by_lower[name] for name in FAMILY_HEADERS if name in by_lower), None)
        if label_header and family_header:
            raise ValueError(
                f"{item.path.name} has both a label column ({label_header!r}) and a family column "
                f"({family_header!r}); keep one of the two"
            )
        if family_header is not None:
            codes, left_out = _codes_from_families(raw[family_header])
        elif label_header is not None:
            codes, left_out = _codes_from_labels(raw[label_header], mapping)
        else:
            codes, left_out = np.zeros(len(raw), dtype="int64"), Counter()

        is_attack = codes > 0
        drop = [header for header in (label_header, family_header)
                if header is not None and header not in (config.LABEL_COLUMN, config.ATTACK_TYPE_COLUMN)]
        raw = raw.drop(columns=drop)
        raw[config.LABEL_COLUMN] = np.where(is_attack, codes, 0).astype("int64")
        raw[config.ATTACK_TYPE_COLUMN] = [
            config.TrackLabel(int(code)).name.lower() if code > 0 else "" for code in codes
        ]

        recorded = raw.loc[~is_attack & (codes >= 0)]
        injected = raw.loc[is_attack]
        clean_result = ingestion.ingest(recorded, default_data_source=config.DataSource.REAL_RECORDED)
        clean_parts.append(clean_result.frame)
        attack_result = (
            ingestion.ingest(
                injected, default_data_source=config.DataSource.SIMULATED_ATTACK,
                attack_mask=np.ones(len(injected), dtype=bool),
            )
            if len(injected) else None
        )
        if attack_result is not None:
            attack_parts.append(attack_result.frame)
        dropped = Counter(clean_result.report.dropped)
        if attack_result is not None:
            dropped.update(attack_result.report.dropped)
        entries.append({
            **item.as_dict(),
            "rows": int(len(raw)),
            "recorded_rows": int(clean_result.report.rows_written),
            "injected_rows": int(attack_result.report.rows_written) if attack_result is not None else 0,
            "injected_by_family": dict(Counter(attack_result.frame[config.ATTACK_TYPE_COLUMN])) if attack_result else {},
            "left_out": dict(left_out),
            "dropped": dict(dropped),
        })

    clean = _merge(clean_parts, empty_adsb())
    attacked = _merge(attack_parts, empty_adsb())
    clean, replaced = _supersede(clean, attacked)
    return AdsBImport(clean, attacked, {
        "files": entries,
        "recorded_rows": int(len(clean)),
        "recorded_aircraft": int(clean["icao24"].nunique()),
        "replaced_recorded_rows": int(replaced),
        "injected_rows": int(len(attacked)),
        "injected_by_family": dict(Counter(attacked[config.ATTACK_TYPE_COLUMN])),
        "left_out_rows": dict(sum((Counter(entry["left_out"]) for entry in entries), Counter())),
        "provenance": {"recorded": config.DataSource.REAL_RECORDED.value,
                       "injected": config.DataSource.SIMULATED_ATTACK.value},
    })


def _supersede(clean: pd.DataFrame, attacked: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop the recorded rows an injected row takes the place of.

    A dataset's injected messages are modifications of recorded ones and carry
    the same aircraft and timestamp. A receiver heard one message at that
    instant, the falsified one, so the original gives way to it; keeping both
    is impossible (windows need unique aircraft-timestamp keys) and inventing
    a timestamp for one of them would be fabricating data.
    """
    if not len(clean) or not len(attacked):
        return clean, 0
    superseded = pd.MultiIndex.from_frame(clean[["icao24", "timestamp"]]).isin(
        pd.MultiIndex.from_frame(attacked[["icao24", "timestamp"]])
    )
    return clean.loc[~superseded].reset_index(drop=True), int(superseded.sum())


def _merge(parts: list[pd.DataFrame], template: pd.DataFrame) -> pd.DataFrame:
    """Ingest the parts again together: overlapping exports must not double their rows."""
    if not parts:
        return template
    return ingestion.ingest(pd.concat(parts, ignore_index=True, sort=False)).frame


def _codes_from_labels(values: pd.Series, mapping: Mapping[int, config.AttackType | None]) -> tuple[np.ndarray, Counter]:
    """Track-label codes for a numeric label column; -1 marks an attack left out."""
    codes = np.zeros(len(values), dtype="int64")
    left_out: Counter = Counter()
    for position, value in enumerate(values):
        if isinstance(value, (bool, np.bool_)):
            if value:
                codes[position] = -1
                left_out["attack without a family"] += 1
            continue
        if pd.isna(value):
            continue  # unlabelled: taken as legitimate
        try:
            code = int(value)
        except (TypeError, ValueError):
            codes[position] = -1
            left_out[f"unparseable label {value!r}"] += 1
            continue
        if code == 0:
            continue
        family = mapping.get(code)
        if family is None:
            codes[position] = -1
            left_out[f"label {code} (no SkyShield family)"] += 1
        else:
            codes[position] = int(config.TrackLabel[family.name])
    return codes, left_out


def _codes_from_families(values: pd.Series) -> tuple[np.ndarray, Counter]:
    """Track-label codes for a column of SkyShield family names; -1 marks an unknown name."""
    codes = np.zeros(len(values), dtype="int64")
    left_out: Counter = Counter()
    for position, value in enumerate(values):
        if pd.isna(value) or not str(value).strip():
            continue
        family = FAMILY_NAMES.get(str(value).strip().lower().replace("-", "_").replace(" ", "_"))
        if family is None:
            codes[position] = -1
            left_out[f"unknown family {value!r}"] += 1
        else:
            codes[position] = int(config.TrackLabel[family.name])
    return codes, left_out


# ---------------------------------------------------------------------------
# GNSS tracking features: TEXBAT and OAKBAT extracts
# ---------------------------------------------------------------------------


def load_gnss(files: Sequence[SourceFile]) -> dict[str, pd.DataFrame]:
    """Battery name -> tracking records in the :mod:`ml_pipeline.gnss_module` contract.

    Each file becomes one or more scenarios (``icao24`` holds the scenario
    name, since the detector groups by it) with the canonical feature columns
    and an ``is_spoofed`` flag. Rows are tagged ``real_recorded``: the batteries
    are recordings, and so are their spoofed epochs.
    """
    batteries: dict[str, list[pd.DataFrame]] = {}
    for item in files:
        raw = ingestion.load_file(item.path)
        raw.columns = [str(column).strip() for column in raw.columns]
        by_lower = {column.lower(): column for column in raw.columns}
        headers = {
            name: next((by_lower[alias] for alias in aliases if alias in by_lower), None)
            for name, aliases in GNSS_COLUMN_ALIASES.items()
        }
        missing = [name for name in ("timestamp", "is_spoofed", *gnss_module.GNSS_FEATURES) if headers[name] is None]
        if missing:
            raise ValueError(
                f"{item.path.name} lacks the columns {missing}. A tracking-feature table needs "
                f"timestamp, is_spoofed and {list(gnss_module.GNSS_FEATURES)}; other spellings are "
                "listed in datasets.GNSS_COLUMN_ALIASES."
            )
        scenario = (
            raw[headers["scenario"]].astype("str").str.strip()
            if headers["scenario"] is not None else pd.Series(item.path.stem, index=raw.index)
        )
        frame = pd.DataFrame({"icao24": scenario})
        frame["timestamp"] = ingestion.utc_timestamps(raw[headers["timestamp"]])
        for name in gnss_module.GNSS_FEATURES:
            frame[name] = pd.to_numeric(raw[headers[name]], errors="coerce").astype("float64")
        frame["is_spoofed"] = _spoofed_flags(raw[headers["is_spoofed"]], item.path.name)
        frame["data_source"] = config.DataSource.REAL_RECORDED.value
        frame["attack_type"] = np.where(frame["is_spoofed"], gnss_module.GNSS_SPOOFING, "")
        frame["battery"] = item.source
        if frame["timestamp"].isna().any():
            raise ValueError(
                f"{item.path.name}: {int(frame['timestamp'].isna().sum())} timestamp(s) could not be read; "
                "use epoch seconds, an ISO-8601 string or a datetime"
            )
        batteries.setdefault(item.source, []).append(frame)

    merged = {name: pd.concat(parts, ignore_index=True, sort=False) for name, parts in batteries.items()}
    for name, records in merged.items():
        per_scenario = records.groupby("icao24")["is_spoofed"].agg(["any", "all"])
        if not per_scenario["any"].any() or per_scenario["any"].all():
            raise ValueError(
                f"the {name} battery needs clean and spoofed scenarios to calibrate a false-alarm "
                f"threshold; found {int(per_scenario['any'].sum())} spoofed of {len(per_scenario)}"
            )
        if not (per_scenario["any"] & ~per_scenario["all"]).any():
            raise ValueError(
                f"the {name} battery has no scenario with both clean and spoofed epochs. Leave-one-scenario-out "
                "scores each held-out scenario on its own, so one that is entirely clean or entirely spoofed "
                "cannot be evaluated: label the epochs, as a recording that starts clean and is spoofed from "
                "some epoch on"
            )
    return merged


def _spoofed_flags(values: pd.Series, name: str) -> pd.Series:
    """Boolean spoofing flags from 0/1, true/false or clean/spoofed; blanks are an error."""
    numeric = pd.to_numeric(values, errors="coerce")
    flags = pd.Series(False, index=values.index, dtype="bool")
    known = numeric.notna()
    flags[known] = numeric[known] != 0
    text = values[~known].astype("str").str.strip().str.lower()
    truthy = {"true", "t", "yes", "y", "spoofed", "attack"}
    falsy = {"false", "f", "no", "n", "clean", "genuine"}
    unknown = text[~text.isin(truthy | falsy)]
    if len(unknown):
        raise ValueError(
            f"{name}: is_spoofed has {len(unknown)} value(s) it cannot read (first: {unknown.iloc[0]!r}); "
            "use 1 for spoofed epochs and 0 for clean ones"
        )
    flags[~known] = text.isin(truthy)
    return flags


# ---------------------------------------------------------------------------
# What the detectors can use
# ---------------------------------------------------------------------------


def survey(frame: pd.DataFrame, *, window_size: int, min_track_messages: int,
           max_gap_s: float = features.WindowConfig().max_gap_s) -> dict:
    """Size up an ingested frame before any model is trained on it.

    Windows never span a coverage gap, so what matters is not an aircraft's
    total number of messages but the longest run it delivered without one.
    """
    if not len(frame):
        return {"rows": 0, "aircraft": 0, "aircraft_with_windows": 0, "aircraft_long_enough": 0,
                "longest_run_messages": 0, "regions": 0, "flight_dates": 0,
                "window_size": int(window_size), "min_track_messages": int(min_track_messages)}
    ordered = frame.sort_values(["icao24", "timestamp"], kind="stable")
    gaps = ordered.groupby("icao24")["timestamp"].diff().dt.total_seconds()
    runs = ordered.assign(_segment=(gaps.isna() | (gaps > max_gap_s)).cumsum()).groupby(["icao24", "_segment"]).size()
    longest_run = runs.groupby(level="icao24").max()
    messages = ordered.groupby("icao24").size()
    return {
        "rows": int(len(frame)),
        "aircraft": int(len(messages)),
        "aircraft_with_windows": int((longest_run >= window_size).sum()),
        "aircraft_long_enough": int((messages >= min_track_messages).sum()),
        "longest_run_messages": int(longest_run.max()),
        "regions": int(frame[config.REGION_COLUMN].nunique()),
        "flight_dates": int(frame[config.FLIGHT_DATE_COLUMN].nunique()),
        "window_size": int(window_size),
        "min_track_messages": int(min_track_messages),
    }


def usability(stats: dict, *, attacks_per_family: int, families: int = len(config.AttackType)) -> tuple[list[str], list[str]]:
    """(fatal, warning) reasons the frame cannot serve every experiment.

    Fatal: nothing to learn from, or too few victims for the attack simulator.
    A warning means an E6 strategy will be skipped, because holding out whole
    regions or days leaves nothing to train, validate and test on.
    """
    fatal, warning = [], []
    if not stats["rows"]:
        fatal.append("the import produced no rows; check the file's column names against config.ADSB_COLUMN_ALIASES")
    elif not stats["aircraft_with_windows"]:
        fatal.append(
            f"no aircraft delivered {stats['window_size']} messages without a coverage gap "
            f"(longest run: {stats['longest_run_messages']}); windows cannot be built from it"
        )
    needed = families * attacks_per_family
    if stats["aircraft_long_enough"] < needed:
        fatal.append(
            f"the attack simulator needs {needed} aircraft with at least {stats['min_track_messages']} "
            f"messages each ({families} families x {attacks_per_family}), found {stats['aircraft_long_enough']}: "
            "lower --min-track-messages together with --attack-messages, or --attacks-per-family, "
            "or import longer captures"
        )
    if stats["regions"] < 3:
        warning.append(f"E6 cross-region is skipped: holding out regions needs three, found {stats['regions']}")
    if stats["flight_dates"] < 3:
        warning.append(f"E6 cross-time is skipped: holding out days needs three, found {stats['flight_dates']}")
    return fatal, warning


# ---------------------------------------------------------------------------
# Everything found under data/raw
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealData:
    """What ``data/raw`` holds for the experiment harness."""

    inventory: Inventory
    adsb: AdsBImport
    gnss: dict[str, pd.DataFrame]
    """Battery name -> tracking records; empty without TEXBAT/OAKBAT extracts."""

    @property
    def has_adsb(self) -> bool:
        return bool(self.inventory.of(*ADSB_SOURCES))

    def report(self) -> dict:
        return {
            "root": str(self.inventory.root),
            "files": [item.as_dict() for item in self.inventory.files],
            "adsb": self.adsb.report,
            "gnss": {
                name: {
                    "records": int(len(records)), "scenarios": int(records["icao24"].nunique()),
                    "spoofed_scenarios": int(records.groupby("icao24")["is_spoofed"].any().sum()),
                    "spoofed_records": int(records["is_spoofed"].sum()),
                }
                for name, records in self.gnss.items()
            },
        }


def load(root: Path | str | None = None, label_map: Mapping[int, config.AttackType | None] | None = None) -> RealData:
    """Import every real-data file under ``root`` (``data/raw`` by default)."""
    inventory = discover(root)
    adsb_files = inventory.of(*ADSB_SOURCES)
    return RealData(
        inventory=inventory,
        adsb=load_adsb(adsb_files, label_map) if adsb_files else AdsBImport(empty_adsb(), empty_adsb(), {"files": []}),
        gnss=load_gnss(inventory.of(*GNSS_SOURCES)),
    )


def gnss_reference(clean: pd.DataFrame, seed: int = config.DEFAULT_SEED) -> pd.DataFrame:
    """A simulated receiver's record for every aircraft of an imported capture.

    Real ADS-B files come without GNSS, so the cross-source stream would have
    nothing to compare against. This gives each recorded flight a receiver
    following the sample generator's noise model, tagged ``simulated_clean``
    like any other generated row. What the consistency check then measures is
    how far each reported position is from that reference.
    """
    from scripts import generate_sample_data as generator  # the receiver model lives with the generator

    receiver = np.random.default_rng(seed)
    ordered = clean.sort_values(["icao24", "timestamp"], kind="stable")
    parts = []
    for identity, track in ordered.groupby("icao24", sort=False):
        stamps = track["timestamp"]
        region = str(track[config.REGION_COLUMN].iloc[0]) if config.REGION_COLUMN in track else ""
        parts.append(generator.gnss_records(
            str(identity), region, stamps.iloc[0], (stamps - stamps.iloc[0]).dt.total_seconds().to_numpy(dtype="float64"),
            track["latitude"].to_numpy(dtype="float64"), track["longitude"].to_numpy(dtype="float64"),
            track["altitude"].to_numpy(dtype="float64"), receiver,
        ))
    if not parts:
        return pd.DataFrame({column: pd.Series(dtype="float64" if column not in ("icao24", "region", "data_source") else "str")
                             for column in generator.GNSS_COLUMNS})
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# python -m ml_pipeline.datasets: what is under data/raw, and can it be used?
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Inventory the raw directory and say whether the experiments can run on it.

    The verdict comes from the harness's own rule, so a capture announced as
    usable here starts, and one refused here names every reason. The exit
    status is 1 when ADS-B files were found but cannot be used.
    """
    import argparse
    import json

    from scripts.run_experiments import (  # the defaults and the rule live with the harness
        DATASET_CHOICES, RunSettings, _parse_label_map, dataset_kind, label_mapping,
    )

    parser = argparse.ArgumentParser(
        description=f"Inventory the real-data folders and say whether the experiments can run on them. {config.SAFETY_BANNER}")
    parser.add_argument("--raw-dir", default=None,
                        help=f"directory holding {', '.join(source + '/' for source in SOURCES)} (default: {config.DATA.raw})")
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default="auto",
                        help="what a run would be built on: real ADS-B files when there are any (auto), always (real) or never (bootstrap)")
    parser.add_argument("--attacks-per-family", type=int, default=RunSettings.attacks_per_family)
    parser.add_argument("--min-track-messages", type=int, default=RunSettings.min_track_messages,
                        help="as for the harness: aircraft below this many messages are not attacked")
    parser.add_argument("--label-map", action="append", default=[], metavar="LABEL=FAMILY",
                        help="as for the harness, for example --label-map 3=drift")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON instead of a summary")
    args = parser.parse_args(argv)

    try:
        label_map = _parse_label_map(args.label_map)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    settings = RunSettings(dataset=args.dataset, raw_dir=args.raw_dir, attacks_per_family=args.attacks_per_family,
                           min_track_messages=args.min_track_messages, label_map=label_map)
    real = load(settings.raw_dir, label_mapping(settings))
    try:
        kind = dataset_kind(settings, real)
    except ValueError as error:
        parser.error(str(error))  # exits 2 with the reason on stderr
    fatal: list[str] = []
    warnings: list[str] = []
    stats = None
    if kind == "real":
        stats = survey(real.adsb.clean, window_size=settings.window_size, min_track_messages=settings.min_track_messages)
        fatal, warnings = usability(stats, attacks_per_family=settings.attacks_per_family)

    if args.json:
        print(json.dumps({**real.report(), "dataset": kind, "survey": stats, "fatal": fatal, "warnings": warnings}, indent=2))
        return 1 if fatal else 0

    print(config.SAFETY_BANNER)
    print(f"raw directory: {real.inventory.root}")
    for item in real.inventory.files:
        print(f"  {item.source}/{item.path.name}  {item.size_bytes:,} bytes  sha256 {item.sha256[:16]}")
    if not real.inventory.files:
        print("  (no real-data files)")
    report = real.adsb.report
    if real.has_adsb:
        injected = ", ".join(f"{count} {family}" for family, count in report["injected_by_family"].items())
        print(f"ADS-B: {len(report['files'])} file(s), {report['recorded_rows']:,} recorded rows of {report['recorded_aircraft']} aircraft, "
              f"{report['injected_rows']:,} rows injected by the dataset" + (f" ({injected})" if injected else "")
              + f", {report['replaced_recorded_rows']:,} recorded rows replaced by injected ones")
        if report["left_out_rows"]:
            print("  left out: " + ", ".join(f"{count} {reason}" for reason, count in report["left_out_rows"].items()))
        print(f"  {stats['aircraft']} aircraft, {stats['aircraft_with_windows']} with a {stats['window_size']}-message run free of gaps, "
              f"{stats['aircraft_long_enough']} with at least {stats['min_track_messages']} messages; longest run "
              f"{stats['longest_run_messages']:,} messages; {stats['regions']} region(s), {stats['flight_dates']} flight date(s)")
    for name, records in sorted(real.gnss.items()):
        spoofed = int(records.groupby("icao24")["is_spoofed"].any().sum())
        print(f"GNSS battery {name}: {len(records):,} records, {records['icao24'].nunique()} scenarios, {spoofed} with spoofed epochs")
    print(f"the experiment harness would run on: {'the imported flights' if kind == 'real' else 'the bootstrap sample'}")
    for reason in fatal:
        print(f"  cannot run: {reason}")
    for warning in warnings:
        print(f"  note: {warning}")
    return 1 if fatal else 0


if __name__ == "__main__":
    raise SystemExit(main())
