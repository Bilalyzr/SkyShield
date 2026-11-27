"""Leakage-safe splitting of aircraft tracks into train, validation and test sets.

Rows are never shuffled. Whole aircraft (``icao24``) are assigned, so the
consecutive timestamps of one flight always land in the same split. Three
strategies are supported, each adding to that rule (see
``config.SPLIT_EXCLUSIVE_KEYS``):

- ``flight``: in-domain. Every aircraft appears in exactly one split; regions
  and days may occur in all of them. Each region's aircraft are distributed so
  that every split sees every region.
- ``cross_region``: additionally whole regions are held out for validation and
  test.
- ``cross_time``: additionally whole UTC calendar days are held out.

Real aircraft fly on many days and in many regions. In the two held-out
strategies, rows of a training aircraft that fall in a held-out region or day
would leak either the aircraft or the held-out group into the other split.
Such rows are marked ``excluded`` instead of being written to any split, and
the manifest records how many there are.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from ml_pipeline import config, ingestion

EXCLUDED = "excluded"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1

#: Column whose whole values are held out by each held-out strategy.
HELD_OUT_KEYS = {
    config.SplitStrategy.CROSS_REGION: config.REGION_COLUMN,
    config.SplitStrategy.CROSS_TIME: config.FLIGHT_DATE_COLUMN,
}


class LeakageError(RuntimeError):
    """Two splits share a value of a column that must belong to one split only."""


# ---------------------------------------------------------------------------
# Aircraft-level view
# ---------------------------------------------------------------------------


def aircraft_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per aircraft: its row count, primary region, and every region and
    flight date it appears in."""
    required = ["icao24", config.REGION_COLUMN, config.FLIGHT_DATE_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"frame lacks the columns {missing}; ingest it first")

    by_region = frame.groupby(["icao24", config.REGION_COLUMN], sort=True).size().rename("rows").reset_index()
    primary = (
        by_region.sort_values(["rows", config.REGION_COLUMN], ascending=[False, True], kind="stable")
        .drop_duplicates("icao24", keep="first")
        .set_index("icao24")[config.REGION_COLUMN]
        .rename("primary_region")
    )
    regions = by_region.groupby("icao24", sort=True)[config.REGION_COLUMN].agg(frozenset).rename("regions")
    dates = (
        frame[["icao24", config.FLIGHT_DATE_COLUMN]]
        .drop_duplicates()
        .groupby("icao24", sort=True)[config.FLIGHT_DATE_COLUMN]
        .agg(frozenset)
        .rename("flight_dates")
    )
    rows = by_region.groupby("icao24", sort=True)["rows"].sum().rename("rows")
    return pd.concat([rows, primary, regions, dates], axis=1).reset_index()


def _fraction_map(fractions: Mapping[str, float] | None) -> dict[str, float]:
    if fractions is None:
        fractions = {split.value: share for split, share in config.SPLIT_FRACTIONS.items()}
    mapping = {split: float(fractions[split]) for split in (split.value for split in config.Split)}
    if not np.isclose(sum(mapping.values()), 1.0) or any(share < 0 for share in mapping.values()):
        raise ValueError(f"split fractions must be non-negative and sum to 1, got {mapping}")
    return mapping


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------


def _assign_in_domain(units: pd.DataFrame, fractions: Mapping[str, float], rng: np.random.Generator) -> pd.Series:
    """Split name per aircraft, filling each split's row target.

    Aircraft are ordered by the share of their region's rows that precedes them,
    so every region is spread uniformly along the sequence. Filling the targets
    along that order gives every split, also on a small dataset, a proportional
    share of every region's rows.
    """
    ordered = units.iloc[rng.permutation(len(units))].sort_values("primary_region", kind="stable")
    region_rows = ordered.groupby("primary_region", sort=False)["rows"].transform("sum")
    rows_before = ordered.groupby("primary_region", sort=False)["rows"].cumsum() - ordered["rows"]
    position = (rows_before + rng.random(len(ordered)) * ordered["rows"]) / region_rows
    ordered = ordered.assign(position=position).sort_values("position", kind="stable")

    remaining = {split: share * float(ordered["rows"].sum()) for split, share in fractions.items()}
    assignment = pd.Series(index=units.index, dtype="object")
    for icao24, rows in ordered["rows"].items():
        split = max(remaining, key=remaining.get)
        assignment.at[icao24] = split
        remaining[split] -= float(rows)
    return assignment


def _closest_fit(
    sizes: pd.Series, available: Sequence[str], target: float, tie_break: Mapping[str, float], max_groups: int
) -> list[str]:
    """The group, or the fewest groups, whose row count comes closest to ``target``.

    Starts from the single closest group and adds groups only while each one
    brings the total closer to the target.
    """
    chosen = [min(available, key=lambda name: (abs(sizes[name] - target), tie_break[name]))]
    total = float(sizes[chosen[0]])
    while len(chosen) < max_groups:
        options = [
            name for name in available
            if name not in chosen and abs(total + sizes[name] - target) < abs(total - target)
        ]
        if not options:
            break
        name = min(options, key=lambda option: (abs(total + sizes[option] - target), tie_break[option]))
        chosen.append(name)
        total += float(sizes[name])
    return chosen


def _select_held_out(sizes: pd.Series, fractions: Mapping[str, float], rng: np.random.Generator, kind: str) -> dict[str, str]:
    """Whole groups (regions or days) for the validation and test areas.

    Each area takes the groups whose size comes closest to its row target, so
    that training keeps the largest possible share. At least one group is left
    for each of the other areas.
    """
    names = sorted(sizes.index)
    if len(names) < 3:
        raise ValueError(
            f"holding out {kind} needs at least three of them, found {len(names)}; "
            f"use the {config.SplitStrategy.FLIGHT.value} strategy for this dataset"
        )
    tie_break = dict(zip(names, rng.random(len(names))))
    total = float(sizes.sum())
    available = list(names)
    held: dict[str, str] = {}
    # Validation must leave a group for test and one for train; test must leave one for train.
    for split, reserve in (("val", 2), ("test", 1)):
        chosen = _closest_fit(sizes, available, fractions[split] * total, tie_break, max_groups=len(available) - reserve)
        held.update({name: split for name in chosen})
        available = [name for name in available if name not in chosen]
    return held


def _assign_held_out(frame: pd.DataFrame, key_column: str, held: Mapping[str, str]) -> pd.Series:
    """Split name per row for a held-out strategy, with unresolvable rows excluded."""
    area = frame[key_column].map(held).fillna(config.Split.TRAIN.value)

    counts = (
        pd.DataFrame({"icao24": frame["icao24"].to_numpy(), "area": area.to_numpy()})
        .groupby(["icao24", "area"], sort=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    touches_train = counts["area"].eq(config.Split.TRAIN.value).groupby(counts["icao24"], sort=True).any()

    away = counts.loc[~counts["icao24"].map(touches_train)]
    keep_area = (
        away.sort_values(["rows", "area"], ascending=[False, True], kind="stable")
        .drop_duplicates("icao24", keep="first")
        .set_index("icao24")["area"]
    )

    result = area.astype("object").copy()
    in_train_aircraft = frame["icao24"].map(touches_train).to_numpy(dtype=bool)
    is_held_out = area.to_numpy() != config.Split.TRAIN.value

    # A training aircraft cannot appear in a held-out group.
    result[in_train_aircraft & is_held_out] = EXCLUDED
    # An aircraft seen in both held-out areas belongs to the one where it has more rows.
    mixed = ~in_train_aircraft & is_held_out & (area.to_numpy() != frame["icao24"].map(keep_area).to_numpy())
    result[mixed] = EXCLUDED
    return result


def assign_splits(
    frame: pd.DataFrame,
    strategy: config.SplitStrategy | str = config.SplitStrategy.FLIGHT,
    seed: int = config.DEFAULT_SEED,
    fractions: Mapping[str, float] | None = None,
) -> pd.Series:
    """Split name per row (``train``, ``val``, ``test`` or ``excluded``).

    The result is a deterministic function of the frame, the strategy and the seed.
    """
    strategy = config.SplitStrategy(strategy)
    fractions = _fraction_map(fractions)
    units = aircraft_table(frame).set_index("icao24")
    rng = np.random.default_rng(seed)

    if strategy is config.SplitStrategy.FLIGHT:
        per_aircraft = _assign_in_domain(units, fractions, rng)
        return frame["icao24"].map(per_aircraft).rename("split")

    key_column = HELD_OUT_KEYS[strategy]
    held = _select_held_out(frame.groupby(key_column).size(), fractions, rng, key_column)
    return _assign_held_out(frame, key_column, held).rename("split")


# ---------------------------------------------------------------------------
# Leakage checks and persistence
# ---------------------------------------------------------------------------


def assert_no_leakage(parts: Mapping[str, pd.DataFrame], strategy: config.SplitStrategy | str) -> None:
    """Raise :class:`LeakageError` if two splits share an exclusive value."""
    keys = config.SPLIT_EXCLUSIVE_KEYS[config.SplitStrategy(strategy)]
    names = [name for name in parts if name in (split.value for split in config.Split)]
    for first, second in combinations(names, 2):
        shared = exclusive_values(parts[first], keys) & exclusive_values(parts[second], keys)
        if shared:
            raise LeakageError(f"{first} and {second} share {list(keys)} values: {sorted(shared)[:5]}")


def exclusive_values(part: pd.DataFrame, keys: Sequence[str]) -> set[tuple]:
    """The distinct tuples of ``keys`` present in ``part``."""
    return set(map(tuple, part[list(keys)].to_numpy()))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_summary(frame: pd.DataFrame) -> dict:
    aircraft = sorted(frame["icao24"].unique().tolist())
    return {
        "rows": int(len(frame)),
        "aircraft": len(aircraft),
        "icao24_sha256": hashlib.sha256("\n".join(aircraft).encode()).hexdigest(),
        "regions": sorted(frame[config.REGION_COLUMN].unique().tolist()),
        "flight_dates": sorted(frame[config.FLIGHT_DATE_COLUMN].unique().tolist()),
    }


def write_splits(
    frame: pd.DataFrame,
    output_dir: Path | str,
    strategy: config.SplitStrategy | str = config.SplitStrategy.FLIGHT,
    *,
    seed: int = config.DEFAULT_SEED,
    fractions: Mapping[str, float] | None = None,
    source: Path | None = None,
) -> dict:
    """Write ``train``/``val``/``test`` Parquet files and a manifest into ``output_dir``.

    The leakage check runs before anything is written.
    """
    strategy = config.SplitStrategy(strategy)
    fractions = _fraction_map(fractions)
    assignment = assign_splits(frame, strategy, seed, fractions)
    chosen = assignment.to_numpy()
    parts = {
        split.value: frame.loc[chosen == split.value].reset_index(drop=True)
        for split in config.Split
    }
    assert_no_leakage(parts, strategy)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        ingestion.write_parquet(part, output_dir / f"{name}.parquet")

    total = int(sum(len(part) for part in parts.values()))
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "banner": config.SAFETY_BANNER,
        "strategy": strategy.value,
        "seed": int(seed),
        "fractions_target": fractions,
        "fractions_actual": {name: len(part) / total if total else 0.0 for name, part in parts.items()},
        "exclusive_keys": list(config.SPLIT_EXCLUSIVE_KEYS[strategy]),
        "splits": {name: _split_summary(part) for name, part in parts.items()},
        "excluded_rows": int((chosen == EXCLUDED).sum()),
        "source": {"file": str(source) if source else None, "sha256": _file_sha256(source) if source else None, "rows": int(len(frame))},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_splits(directory: Path | str) -> dict[str, pd.DataFrame]:
    """Read the split Parquet files written by :func:`write_splits`."""
    directory = Path(directory)
    return {
        split.value: pd.read_parquet(directory / f"{split.value}.parquet")
        for split in config.Split
    }


def read_manifest(directory: Path | str) -> dict:
    return json.loads((Path(directory) / MANIFEST_NAME).read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split clean tracks into leakage-safe Parquet files.")
    parser.add_argument("--input", required=True, help="clean Parquet file from ml_pipeline.ingestion")
    parser.add_argument("--output", required=True, help="directory; each strategy gets a sub-directory")
    parser.add_argument(
        "--strategy",
        nargs="+",
        default=[strategy.value for strategy in config.SplitStrategy],
        choices=[strategy.value for strategy in config.SplitStrategy],
    )
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args(argv)

    frame = pd.read_parquet(args.input)
    for name in args.strategy:
        manifest = write_splits(frame, Path(args.output) / name, name, seed=args.seed, source=Path(args.input))
        summary = ", ".join(
            f"{split}: {part['rows']:,} rows / {part['aircraft']} aircraft ({manifest['fractions_actual'][split]:.1%})"
            for split, part in manifest["splits"].items()
        )
        print(f"{name:>13}: {summary}, excluded {manifest['excluded_rows']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
