"""Ingestion of ADS-B state vectors.

Loads CSV, JSON and Parquet files, validates them against the canonical state
vector schema, removes duplicate timestamps and corrupt rows, and writes clean
Parquet. Every surviving row carries an explicit ``data_source`` tag.

Accepted layouts:

- OpenSky's live and historical REST API JSON (``{"time": ..., "states": [...]}``)
- Columnar CSV, JSON or Parquet whose headers are mapped onto the canonical
  names through ``config.ADSB_COLUMN_ALIASES``
- An in-memory DataFrame

Rows are only dropped when they cannot be made structurally valid. Nothing is
rejected for being physically implausible: impossible motion must reach the
physics rule engine.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml_pipeline import config, geo

#: Column order of OpenSky's ``states`` array. ``None`` marks fields that are
#: not carried over (the sensor list).
OPENSKY_STATE_FIELDS: tuple[str | None, ...] = (
    "icao24", "callsign", "origin_country", "time_position", "last_contact",
    "longitude", "latitude", "altitude", "onground", "velocity", "heading",
    "vertical_rate", None, "geo_altitude", "squawk", "spi", "position_source",
)

#: Two rows sharing an aircraft identity and timestamp are contradictory once
#: their positions are further apart than this. A transport aeroplane covers
#: about 250 m in the one-second resolution of OpenSky's integer timestamps.
CONFLICT_RADIUS_M = 250.0

#: Edge length of the grid cell used as the region of flights outside every
#: named region. Such a region is named ``cell_<latitude index>_<longitude
#: index>``, counting 5-degree cells from the equator and the antimeridian.
GRID_CELL_DEGREES = 5.0

DATA_SOURCE_COLUMN = config.DATA_SOURCE_COLUMN
REGION_COLUMN = config.REGION_COLUMN
FLIGHT_DATE_COLUMN = config.FLIGHT_DATE_COLUMN

_ARROW_TYPES = {
    "icao24": pa.string(),
    "timestamp": pa.timestamp("ns", tz="UTC"),
    "latitude": pa.float64(),
    "longitude": pa.float64(),
    "altitude": pa.float64(),
    "velocity": pa.float64(),
    "heading": pa.float64(),
    "vertical_rate": pa.float64(),
    DATA_SOURCE_COLUMN: pa.string(),
    REGION_COLUMN: pa.string(),
    FLIGHT_DATE_COLUMN: pa.string(),
}

OPTIONAL_NUMERIC_COLUMNS = ("altitude", "velocity", "heading", "vertical_rate")
REQUIRED_COLUMNS = ("icao24", "timestamp", "latitude", "longitude")


class SchemaError(ValueError):
    """The source does not carry the required state-vector columns."""


@dataclass(frozen=True)
class IngestionReport:
    """What validation and deduplication did to the source rows."""

    rows_read: int
    rows_written: int
    dropped: dict[str, int]
    """Dropped rows per reason. The counts sum to ``rows_read - rows_written``
    before duplicates are removed."""
    coerced: dict[str, int]
    """Optional values that were unparseable or out of range and became NaN."""
    added_columns: tuple[str, ...]
    """Optional columns the source lacked; they were added as NaN."""
    duplicate_rows: int
    conflicting_duplicates: int
    sources: tuple[str, ...]

    def as_dict(self) -> dict:
        return {
            "rows_read": self.rows_read,
            "rows_written": self.rows_written,
            "dropped": dict(self.dropped),
            "coerced": dict(self.coerced),
            "added_columns": list(self.added_columns),
            "duplicate_rows": self.duplicate_rows,
            "conflicting_duplicates": self.conflicting_duplicates,
            "sources": list(self.sources),
        }


@dataclass(frozen=True)
class IngestionResult:
    frame: pd.DataFrame
    report: IngestionReport


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_source(source) -> pd.DataFrame:
    """Read a file path, several paths or a DataFrame into one raw frame."""
    if isinstance(source, pd.DataFrame):
        return source.copy()

    paths = [source] if isinstance(source, (str, Path)) else list(source)
    if not paths:
        raise ValueError("no source given")
    frames = [load_file(Path(path)) for path in paths]
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True, sort=False)


def load_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        return read_json(path)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise ValueError(f"unsupported file type {suffix!r}: expected .csv, .json or .parquet")


def read_json(path: Path) -> pd.DataFrame:
    with Path(path).open(encoding="utf-8") as handle:
        return frame_from_json(json.load(handle))


def frame_from_json(payload) -> pd.DataFrame:
    """Frame from an OpenSky ``states`` document, a list of records or a column mapping."""
    if isinstance(payload, dict) and "states" in payload:
        return opensky_states_to_frame(payload["states"], payload.get("time"))
    if isinstance(payload, dict):
        return pd.DataFrame(payload)
    if isinstance(payload, list):
        return pd.DataFrame(payload)
    raise ValueError("JSON payload must be an object or a list of records")


def opensky_states_to_frame(states: Sequence[Sequence], reference_time=None) -> pd.DataFrame:
    """OpenSky's positional ``states`` array as a frame with canonical column names."""
    frame = pd.DataFrame([dict(zip(OPENSKY_STATE_FIELDS, state)) for state in states])
    if "time_position" in frame and reference_time is not None:
        # Rows without a position update keep the time of the response.
        frame["time_position"] = frame["time_position"].where(frame["time_position"].notna(), reference_time)
    return frame


# ---------------------------------------------------------------------------
# Normalisation and validation
# ---------------------------------------------------------------------------


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename source headers to canonical names; leave unknown columns untouched."""
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    rename: dict[object, str] = {}
    claimed: set[object] = set()
    for canonical in config.ADSB_COLUMNS:
        for alias in config.ADSB_COLUMN_ALIASES[canonical]:
            actual = lookup.get(alias.lower())
            if actual is not None and actual not in claimed:
                rename[actual] = canonical
                claimed.add(actual)
                break
    return frame.rename(columns=rename)


def _as_float(series: pd.Series, column: str, coerced: Counter) -> pd.Series:
    """Numeric column as float64. Unparseable and non-finite values become NaN and are counted."""
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    invalid = ~np.isfinite(values.to_numpy()) & series.notna().to_numpy()
    coerced[column] += int(invalid.sum())
    return values.where(~invalid)


def utc_timestamps(series: pd.Series) -> pd.Series:
    """Timestamps as timezone-aware UTC datetimes; unparseable values become NaT.

    Numbers are epoch seconds, milliseconds from 1e11 upwards (browser and
    database exports), microseconds from 1e14 upwards (OpenSky's database) or
    nanoseconds from 1e17 upwards (a pandas column saved as integers). The unit
    is chosen by magnitude and handed to pandas as such — integers are never
    divided, so an epoch converts exactly. Naive datetimes are taken as UTC.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        if series.dt.tz is None:
            return series.dt.tz_localize("UTC").astype("datetime64[ns, UTC]")
        return series.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    if pd.api.types.is_numeric_dtype(series):
        values = series.to_numpy()
        finite = values[np.isfinite(values)] if len(values) else values
        magnitude = float(np.abs(finite).max()) if len(finite) else 0.0
        unit = next(name for limit, name in ((1e11, "s"), (1e14, "ms"), (1e17, "us"), (np.inf, "ns")) if magnitude < limit)
        return pd.Series(pd.to_datetime(values, unit=unit, utc=True, errors="coerce"), index=series.index).astype(
            "datetime64[ns, UTC]")
    return pd.to_datetime(series, utc=True, format="mixed", errors="coerce").astype("datetime64[ns, UTC]")


def assign_region(latitude: pd.Series, longitude: pd.Series) -> pd.Series:
    """Named region for positions inside one of ``config.REGIONS``, else a grid cell."""
    lat = latitude.to_numpy(dtype="float64")
    lon = longitude.to_numpy(dtype="float64")
    region = np.full(len(lat), np.nan, dtype=object)
    for name, box in config.REGIONS.items():
        inside = (lat >= box.lat_min) & (lat <= box.lat_max) & (lon >= box.lon_min) & (lon <= box.lon_max)
        region[inside] = name
    unresolved = pd.isna(region) & ~np.isnan(lat) & ~np.isnan(lon)
    region[unresolved] = [
        f"cell_{int(lat_cell):+03d}_{int(lon_cell):+04d}"
        for lat_cell, lon_cell in zip(
            np.floor(lat[unresolved] / GRID_CELL_DEGREES),
            np.floor(lon[unresolved] / GRID_CELL_DEGREES),
        )
    ]
    return pd.Series(region, index=latitude.index, dtype="str")


def _validate_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, Counter, Counter, tuple[str, ...]]:
    """Enforce canonical types and structural validity.

    Returns the validated rows (unfiltered), the drop reason per row (``None``
    when kept), the counters, and the optional columns that were added as NaN.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise SchemaError(
            f"source lacks the state-vector columns {missing}; "
            "map its headers in config.ADSB_COLUMN_ALIASES"
        )
    added = tuple(column for column in OPTIONAL_NUMERIC_COLUMNS if column not in frame.columns)
    for column in added:
        frame[column] = np.nan

    dropped, coerced = Counter(), Counter()
    identity = frame["icao24"].astype("str").str.strip().str.lower()
    identity_ok = identity.str.fullmatch(config.ICAO24_PATTERN).fillna(False).astype(bool)

    timestamps = utc_timestamps(frame["timestamp"])
    numeric = {
        column: _as_float(frame[column], column, coerced)
        for column in ("latitude", "longitude", *OPTIONAL_NUMERIC_COLUMNS)
    }

    heading = numeric["heading"]
    heading_low, heading_high = config.ADSB_VALUE_BOUNDS["heading"]
    heading_invalid = heading.notna() & ~heading.between(heading_low, heading_high)
    coerced["heading"] += int(heading_invalid.sum())
    numeric["heading"] = heading.where(~heading_invalid)

    lat, lon = numeric["latitude"], numeric["longitude"]
    lat_low, lat_high = config.ADSB_VALUE_BOUNDS["latitude"]
    lon_low, lon_high = config.ADSB_VALUE_BOUNDS["longitude"]

    reason: pd.Series = pd.Series(None, index=frame.index, dtype="object")
    reason[identity.isna()] = "missing_icao24"
    reason[reason.isna() & ~identity_ok] = "invalid_icao24"
    reason[reason.isna() & frame["timestamp"].isna()] = "missing_timestamp"
    reason[reason.isna() & timestamps.isna()] = "invalid_timestamp"

    position_missing = frame["latitude"].isna() | frame["longitude"].isna()
    position_unparseable = (lat.isna() & ~frame["latitude"].isna()) | (lon.isna() & ~frame["longitude"].isna())
    position_present = lat.notna() & lon.notna()
    out_of_range = position_present & ~(
        lat.between(lat_low, lat_high) & lon.between(lon_low, lon_high)
    )
    reason[reason.isna() & position_missing] = "missing_position"
    reason[reason.isna() & position_unparseable] = "invalid_position"
    reason[reason.isna() & out_of_range] = "position_out_of_range"

    validated = pd.DataFrame(
        {
            "icao24": identity,
            "timestamp": timestamps,
            "latitude": lat,
            "longitude": lon,
            "altitude": numeric["altitude"],
            "velocity": numeric["velocity"],
            "heading": numeric["heading"],
            "vertical_rate": numeric["vertical_rate"],
        },
        index=frame.index,
    )
    extra = [column for column in frame.columns if column not in config.ADSB_COLUMNS]
    validated = pd.concat([validated, frame[extra]], axis=1)

    dropped.update(reason[reason.notna()])
    return validated, reason, dropped, coerced, added


def _resolve_provenance(frame: pd.DataFrame, default: config.DataSource, is_attack: pd.Series) -> None:
    if config.DATA_SOURCE_COLUMN in frame:
        existing = frame[DATA_SOURCE_COLUMN].astype("str").str.strip()
        known = {tag.value for tag in config.DataSource}
        unknown = sorted(set(existing.dropna()) - known)
        if unknown:
            raise ValueError(
                f"unknown {DATA_SOURCE_COLUMN} tags {unknown}; expected one of {sorted(known)}"
            )
        frame[DATA_SOURCE_COLUMN] = existing.where(existing.notna(), default.value)
    else:
        frame[DATA_SOURCE_COLUMN] = default.value
    frame[DATA_SOURCE_COLUMN] = frame[DATA_SOURCE_COLUMN].mask(is_attack, config.DataSource.SIMULATED_ATTACK.value)


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Keep the first of the rows sharing an aircraft identity and timestamp.

    Returns the deduplicated frame sorted by aircraft and time, the number of
    rows removed, and how many of those contradicted the kept position.
    """
    keys = ["icao24", "timestamp"]
    ordered = frame.sort_values(keys, kind="stable")
    duplicated = ordered.duplicated(subset=keys, keep="first")

    conflicting = pd.Series(False, index=ordered.index)
    if duplicated.any():
        first_lat = ordered.groupby(keys, sort=False)["latitude"].transform("first")
        first_lon = ordered.groupby(keys, sort=False)["longitude"].transform("first")
        repeats = ordered.loc[duplicated]
        separation = geo.haversine_m(
            repeats["latitude"], repeats["longitude"],
            first_lat.loc[duplicated], first_lon.loc[duplicated],
        )
        conflicting.loc[duplicated] = separation > CONFLICT_RADIUS_M

    kept = ordered.loc[~duplicated].reset_index(drop=True)
    return kept, int(duplicated.sum()), int(conflicting.sum())


def _order_columns(frame: pd.DataFrame) -> pd.DataFrame:
    leading = [
        *config.ADSB_COLUMNS,
        DATA_SOURCE_COLUMN,
        REGION_COLUMN,
        FLIGHT_DATE_COLUMN,
        config.LABEL_COLUMN,
    ]
    ordered = [column for column in leading if column in frame.columns]
    return frame[ordered + [column for column in frame.columns if column not in ordered]]


def ingest(
    source,
    *,
    default_data_source: config.DataSource = config.DataSource.REAL_RECORDED,
    attack_mask=None,
) -> IngestionResult:
    """Validate and deduplicate a source.

    ``default_data_source`` tags rows of sources that carry no ``data_source``
    column. ``attack_mask`` is a boolean array aligned to the input rows that
    marks injected attack records, which are always tagged ``simulated_attack``.
    """
    if default_data_source not in config.DataSource:
        raise ValueError(f"unknown data source {default_data_source!r}")

    raw = load_source(source)
    attack = _attack_column(attack_mask, len(raw))
    if isinstance(source, pd.DataFrame):
        sources: tuple[str, ...] = ("<dataframe>",)
    else:
        paths = [source] if isinstance(source, (str, Path)) else list(source)
        sources = tuple(str(path) for path in paths)

    frame = normalize_columns(raw)
    frame, reason, dropped, coerced, added = _validate_rows(frame)

    attack = pd.Series(attack, index=frame.index)
    _resolve_provenance(frame, default_data_source, attack)

    # Region tags are kept where the source provides them and derived from the position elsewhere.
    if REGION_COLUMN not in frame.columns:
        frame[REGION_COLUMN] = pd.Series(np.nan, index=frame.index, dtype="str")
    frame[REGION_COLUMN] = frame[REGION_COLUMN].where(
        frame[REGION_COLUMN].notna(), assign_region(frame["latitude"], frame["longitude"])
    )
    frame[FLIGHT_DATE_COLUMN] = frame["timestamp"].dt.strftime("%Y-%m-%d")

    kept = reason.isna()
    frame = frame.loc[kept]
    frame, duplicates, conflicts = deduplicate(frame.reset_index(drop=True))

    report = IngestionReport(
        rows_read=len(raw),
        rows_written=len(frame),
        dropped={name: count for name, count in dropped.items() if count},
        coerced={name: count for name, count in coerced.items() if count},
        added_columns=added,
        duplicate_rows=duplicates,
        conflicting_duplicates=conflicts,
        sources=sources,
    )
    return IngestionResult(_order_columns(frame), report)


def _attack_column(attack_mask, length: int) -> np.ndarray:
    if attack_mask is None:
        return np.zeros(length, dtype=bool)
    attack = np.asarray(attack_mask, dtype=bool)
    if attack.shape != (length,):
        raise ValueError(f"attack_mask has shape {attack.shape}, expected ({length},)")
    return attack


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def arrow_schema(frame: pd.DataFrame) -> pa.Schema:
    """Arrow schema fixing the canonical column types; other columns keep their inferred type."""
    inferred = pa.Table.from_pandas(frame, preserve_index=False).schema
    fields = [
        pa.field(column, _ARROW_TYPES.get(column, inferred.field(column).type))
        for column in frame.columns
    ]
    return pa.schema(fields)


def write_parquet(frame: pd.DataFrame, path: Path | str) -> None:
    """Write a frame with the canonical column types."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, schema=arrow_schema(frame), preserve_index=False)
    pq.write_table(table, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate ADS-B state vectors and write clean Parquet.")
    parser.add_argument("--input", nargs="+", required=True, help="CSV, JSON or Parquet files")
    parser.add_argument("--output", required=True, help="clean Parquet file to write")
    parser.add_argument("--report", help="JSON report path (default: next to the output)")
    parser.add_argument(
        "--default-data-source",
        default=config.DataSource.REAL_RECORDED.value,
        choices=[tag.value for tag in config.DataSource],
        help="tag for rows of sources without a data_source column",
    )
    args = parser.parse_args(argv)

    result = ingest(
        [Path(path) for path in args.input],
        default_data_source=config.DataSource(args.default_data_source),
    )
    output = Path(args.output)
    write_parquet(result.frame, output)
    report_path = Path(args.report) if args.report else output.with_suffix(".report.json")
    report_path.write_text(json.dumps(result.report.as_dict(), indent=2), encoding="utf-8")

    print(f"{result.report.rows_read:,} rows read, {result.report.rows_written:,} written to {output}")
    for reason_, count in sorted(result.report.dropped.items()):
        print(f"  dropped {count:>8,}  {reason_}")
    print(f"  dropped {result.report.duplicate_rows:>8,}  duplicate_timestamp "
          f"({result.report.conflicting_duplicates:,} with a contradictory position)")
    for column, count in sorted(result.report.coerced.items()):
        print(f"  set NaN {count:>8,}  {column}")
    if result.report.added_columns:
        print(f"  added as NaN: {', '.join(result.report.added_columns)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
