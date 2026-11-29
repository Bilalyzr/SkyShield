"""Layer 1 - data and splits: generator, ingestion, real-data import and zero-leakage splitting.

Covers F1 (data ingestion) and the data contract of ``ml_pipeline/config.py``:
the safety guardrails that live in the data (provenance tags, the
non-operational banner, structural-only validation) and whole-aircraft splits
whose exclusion rules are asserted, never assumed.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import numpy as np
import pandas as pd
import pytest
import torch
from pathlib import Path
from pydantic import ValidationError
from scripts import generate_sample_data as generator
from ml_pipeline import config, datasets, features, geo, gnss_module, ingestion, splits
from tests.helpers import _track, messages_surviving, opensky_export, regular_frame, small_settings, straight_track, tracking_table, write_gnss_battery, write_mendeley, write_opensky


# ---------------------------------------------------------------------------
# The data contract (ml_pipeline/config.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_env(monkeypatch):
    """Remove every SKYSHIELD_* variable so tests see default settings."""
    for name in list(os.environ):
        if name.startswith("SKYSHIELD_"):
            monkeypatch.delenv(name)


def test_safety_banner_states_the_non_operational_classification():
    assert config.SAFETY_BANNER == "SkyShield Research Prototype — Non-Operational / Simulation Only"
    assert config.OPERATIONAL_STATUS == "non_operational_simulation_only"


def test_provenance_tags_cover_recorded_simulated_and_perturbed_data():
    assert {tag.value for tag in config.DataSource} == {
        "real_recorded",
        "simulated_clean",
        "simulated_attack",
        "adversarial_perturbed",
    }
    assert not config.DataSource.REAL_RECORDED.is_synthetic
    assert all(tag.is_synthetic for tag in config.DataSource if tag is not config.DataSource.REAL_RECORDED)


def test_state_vector_schema_matches_the_prd():
    assert config.ADSB_COLUMNS == (
        "icao24",
        "timestamp",
        "latitude",
        "longitude",
        "altitude",
        "velocity",
        "heading",
        "vertical_rate",
    )
    required = {field.name for field in config.STATE_VECTOR_SCHEMA if field.required}
    assert required == {"icao24", "timestamp", "latitude", "longitude"}


def test_ingestion_bounds_are_structural_only():
    """Impossible motion must survive ingestion so that the physics rule engine can flag it."""
    assert set(config.ADSB_VALUE_BOUNDS) == {"latitude", "longitude", "heading"}


def test_state_vector_dtypes_survive_a_parquet_round_trip(tmp_path):
    """Ingestion casts to the declared dtypes; storing and reading must not alter them."""
    frame = pd.DataFrame(
        {
            "icao24": ["4ca1b2", "a835af"],
            "timestamp": pd.to_datetime([1700000000, 1700000001], unit="s", utc=True),
            "latitude": [51.5, 51.4],
            "longitude": [-0.1, 8.6],
            "altitude": [10000.0, np.nan],
            "velocity": [230.0, 240.0],
            "heading": [90.0, 180.0],
            "vertical_rate": [0.0, -2.0],
        }
    )
    for field in config.STATE_VECTOR_SCHEMA:
        frame[field.name] = frame[field.name].astype(field.dtype)

    path = tmp_path / "state_vectors.parquet"
    frame.to_parquet(path, index=False)
    restored = pd.read_parquet(path)

    declared = {field.name: field.dtype for field in config.STATE_VECTOR_SCHEMA}
    assert {name: str(dtype) for name, dtype in restored.dtypes.items()} == declared


def test_column_aliases_resolve_each_source_header_to_one_canonical_field():
    assert set(config.ADSB_COLUMN_ALIASES) == set(config.ADSB_COLUMNS)
    for canonical, aliases in config.ADSB_COLUMN_ALIASES.items():
        assert aliases[0] == canonical
        assert len(set(aliases)) == len(aliases)
    every_alias = [alias for aliases in config.ADSB_COLUMN_ALIASES.values() for alias in aliases]
    assert len(every_alias) == len(set(every_alias))


def test_split_fractions_partition_the_data():
    assert set(config.SPLIT_FRACTIONS) == set(config.Split)
    assert sum(config.SPLIT_FRACTIONS.values()) == pytest.approx(1.0)


def test_every_split_strategy_keeps_aircraft_disjoint():
    assert set(config.SPLIT_EXCLUSIVE_KEYS) == set(config.SplitStrategy)
    assert all("icao24" in keys for keys in config.SPLIT_EXCLUSIVE_KEYS.values())
    assert config.SPLIT_EXCLUSIVE_KEYS[config.SplitStrategy.CROSS_REGION] == ("icao24", config.REGION_COLUMN)
    assert config.SPLIT_EXCLUSIVE_KEYS[config.SplitStrategy.CROSS_TIME] == ("icao24", config.FLIGHT_DATE_COLUMN)


def test_every_attack_family_has_its_own_track_label():
    assert config.TrackLabel.CLEAN.value == 0
    assert len(config.TrackLabel) == len(config.AttackType) + 1
    for attack in config.AttackType:
        assert config.TrackLabel[attack.name].value > 0


def test_regions_are_valid_and_do_not_overlap():
    assert list(config.REGIONS) == [region.name for region in config.REGIONS.values()]
    boxes = list(config.REGIONS.values())
    for region in boxes:
        assert region.contains(*region.center)
    for i, first in enumerate(boxes):
        for second in boxes[i + 1 :]:
            latitude_overlap = min(first.lat_max, second.lat_max) - max(first.lat_min, second.lat_min)
            longitude_overlap = min(first.lon_max, second.lon_max) - max(first.lon_min, second.lon_min)
            assert latitude_overlap <= 0 or longitude_overlap <= 0, (first.name, second.name)


def test_experiment_catalogue_covers_e1_to_e9_and_every_research_question():
    assert list(config.EXPERIMENTS) == [f"E{number}" for number in range(1, 10)]
    answered_by = {experiment.research_question for experiment in config.EXPERIMENTS.values()}
    assert answered_by == {None, "RQ1", "RQ2", "RQ3", "RQ4", "RQ5"}
    assert all(experiment.metrics for experiment in config.EXPERIMENTS.values())
    assert config.POISON_RATES == (0.01, 0.05, 0.10)


def test_set_global_seeds_makes_every_generator_reproducible(monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    def draw(seed: int) -> tuple[float, float, float]:
        config.set_global_seeds(seed)
        return random.random(), float(np.random.random()), float(torch.rand(1))

    assert draw(1234) == draw(1234)
    assert draw(1234) != draw(5678)
    assert torch.are_deterministic_algorithms_enabled()
    assert os.environ["PYTHONHASHSEED"] == "5678"


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_set_global_seeds_rejects_out_of_range_seeds(seed):
    with pytest.raises(ValueError):
        config.set_global_seeds(seed)


def test_environment_variables_take_precedence_over_the_dotenv_file(tmp_path, clean_env, monkeypatch):
    monkeypatch.setenv("SKYSHIELD_PORT", "9001")
    dotenv = tmp_path / ".env"
    dotenv.write_text("SKYSHIELD_PORT=9002\nSKYSHIELD_LOG_LEVEL=DEBUG\n", encoding="utf-8")

    settings = config.Settings(_env_file=dotenv)

    assert settings.port == 9001
    assert settings.log_level == "DEBUG"


def test_settings_have_working_defaults(tmp_path, clean_env):
    settings = config.Settings(_env_file=None)

    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.log_level == "INFO"
    assert settings.reload is False


def test_settings_reject_invalid_values(tmp_path, clean_env):
    with pytest.raises(ValidationError):
        config.Settings(_env_file=None, port="not-a-port")
    with pytest.raises(ValidationError):
        config.Settings(_env_file=None, log_level="LOUD")


def test_alert_store_defaults_into_the_data_directory(tmp_path, clean_env):
    settings = config.Settings(_env_file=None, data_dir=tmp_path)
    assert settings.sqlalchemy_url == f"sqlite:///{(tmp_path / 'skyshield.db').as_posix()}"

    overridden = config.Settings(_env_file=None, data_dir=tmp_path, database_url="sqlite:///elsewhere.db")
    assert overridden.sqlalchemy_url == "sqlite:///elsewhere.db"


def test_data_layout_is_derived_from_its_root_and_creates_every_directory(tmp_path):
    layout = config.DataLayout.under(tmp_path)

    assert layout.root == tmp_path
    assert layout.raw == tmp_path / "raw"
    assert layout.splits == tmp_path / "processed" / "splits"
    assert layout.experiments == tmp_path / "experiments"
    assert layout.models == tmp_path / "models"

    layout.create()
    layout.create()
    assert all(directory.is_dir() for directory in layout.directories())

# ---------------------------------------------------------------------------
# Sample generator, ingestion, splits
# ---------------------------------------------------------------------------


SEED = config.DEFAULT_SEED
START = "2026-03-02T12:00:00Z"
SPLIT_NAMES = [split.value for split in config.Split]
STRATEGIES = [strategy.value for strategy in config.SplitStrategy]
# Columns that compare two messages and therefore start at the second one.
TRANSITION_COLUMNS = [
    column for column in features.KINEMATIC_COLUMNS
    if column not in ("speed_mps", "vertical_rate_mps", "segment")
]


# ---------------------------------------------------------------------------
# Sample generator
# ---------------------------------------------------------------------------


def test_generator_is_deterministic_for_a_seed():
    first, second = generator.generate(small_settings()), generator.generate(small_settings())
    pd.testing.assert_frame_equal(first.adsb, second.adsb)
    pd.testing.assert_frame_equal(first.gnss, second.gnss)
    assert first.manifest == second.manifest

    other = generator.generate(small_settings(seed=7))
    assert not first.adsb["latitude"].equals(other.adsb["latitude"])


def test_generator_emits_the_requested_schema_and_stays_inside_its_regions():
    adsb = generator.generate(small_settings()).adsb

    assert list(adsb.columns) == list(generator.ADSB_COLUMNS)
    assert str(adsb["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert adsb["icao24"].str.fullmatch(config.ICAO24_PATTERN).all()
    assert set(adsb["data_source"]) == {config.DataSource.SIMULATED_CLEAN.value}
    assert adsb["icao24"].nunique() == 5 * 3  # regions x days x one flight
    assert sorted(adsb["timestamp"].dt.strftime("%Y-%m-%d").unique()) == ["2026-03-02", "2026-03-03", "2026-03-04"]
    assert not adsb.duplicated(["icao24", "timestamp"]).any()

    for region, box in config.REGIONS.items():
        rows = adsb.loc[adsb["region"] == region]
        assert rows["latitude"].between(box.lat_min, box.lat_max).all()
        assert rows["longitude"].between(box.lon_min, box.lon_max).all()


def test_generator_produces_airliner_like_kinematics():
    adsb = generator.generate(small_settings()).adsb

    assert 60.0 < adsb["velocity"].min() < 150.0
    assert 240.0 < adsb["velocity"].max() < 280.0
    assert 1500.0 < adsb["altitude"].min() and adsb["altitude"].max() < 12500.0
    assert -17.0 < adsb["vertical_rate"].min() < -10.0
    assert 10.0 < adsb["vertical_rate"].max() < 17.0
    assert 0.6 < adsb.groupby("icao24")["timestamp"].diff().dt.total_seconds().median() < 1.4
    assert 0.005 < adsb["velocity"].isna().mean() < 0.03  # reported fields drop out now and then


def test_gnss_records_correlate_with_every_adsb_message():
    sample = generator.generate(small_settings())
    keys = ["icao24", "timestamp"]
    gnss_keys = pd.MultiIndex.from_frame(sample.gnss[keys])
    adsb_keys = pd.MultiIndex.from_frame(sample.adsb[keys])
    assert not gnss_keys.duplicated().any()
    assert len(gnss_keys.difference(adsb_keys)) == 0  # every GNSS record belongs to a message

    paired = sample.adsb.merge(sample.gnss, on=keys, suffixes=("", "_gnss"))
    assert len(paired) == len(sample.adsb)
    residual = geo.haversine_m(paired["latitude"], paired["longitude"], paired["gnss_latitude"], paired["gnss_longitude"])
    assert residual.max() < 200.0  # two independent estimates of one position

    numeric = sample.gnss.drop(columns=keys + ["region", "data_source"])
    assert numeric.notna().all().all()
    assert sample.gnss["satellite_count"].between(5, 16).all()
    assert sample.gnss["cn0_db_hz_mean"].between(35.0, 52.0).all()
    assert set(sample.gnss["data_source"]) == {config.DataSource.SIMULATED_CLEAN.value}


def test_generator_repeats_some_rows_exactly():
    sample = generator.generate(small_settings(duplicate_rate=0.01))

    duplicates = sample.manifest["duplicate_rows"]
    assert duplicates == round((len(sample.adsb) - duplicates) * 0.01)
    assert int(sample.adsb.duplicated().sum()) == duplicates


def test_generator_corrupts_rows_that_ingestion_then_rejects(tmp_path):
    sample = generator.generate(small_settings(corruption_rate=0.002))
    generator.write(sample, tmp_path)

    result = ingestion.ingest(tmp_path / generator.ADSB_FILE)

    # Four corruption modes invalidate a row; the fifth sets an impossible heading, which is coerced to NaN.
    dropped = sum(result.report.dropped.values())
    assert dropped + result.report.coerced.get("heading", 0) == sample.manifest["corrupted_rows"]
    assert result.report.rows_written == len(sample.adsb) - dropped


def test_default_settings_generate_more_than_100k_rows():
    sample = generator.generate(generator.GeneratorConfig())

    assert sample.manifest["flights"] == 5 * 6 * 5
    assert len(sample.adsb) > 100_000
    assert len(sample.gnss) == sample.manifest["gnss_rows"]


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

BASE_ROW = {
    "icao24": "4ca1b2",
    "timestamp": "2026-03-02T12:00:00Z",
    "latitude": 51.0,
    "longitude": -0.5,
    "altitude": 10000.0,
    "velocity": 230.0,
    "heading": 90.0,
    "vertical_rate": 0.0,
}


def test_ingestion_drops_corrupt_rows_and_reports_each_reason():
    later = {**BASE_ROW, "timestamp": "2026-03-02T12:00:01Z"}
    frame = pd.DataFrame(
        [
            dict(BASE_ROW),                                              # valid
            {**BASE_ROW, "icao24": None},                                # missing_icao24
            {**BASE_ROW, "icao24": "12345"},                             # invalid_icao24
            {**BASE_ROW, "icao24": "zzzzzz"},                            # invalid_icao24
            {**BASE_ROW, "timestamp": None},                             # missing_timestamp
            {**BASE_ROW, "timestamp": "not a time"},                     # invalid_timestamp
            {**BASE_ROW, "latitude": None},                              # missing_position
            {**BASE_ROW, "longitude": "west"},                           # invalid_position
            {**BASE_ROW, "latitude": 95.0},                              # position_out_of_range
            {**BASE_ROW, "icao24": "A835AF", "heading": 400.0},          # kept: identity lowered, heading NaN
            {**later, "icao24": "a835af", "velocity": 900.0, "vertical_rate": 300.0},  # kept: implausible but valid
            dict(later),                                                 # first of a group sharing a timestamp
            dict(later),                                                 # exact duplicate
            {**later, "latitude": 51.01},                                # duplicate with a contradictory position
        ]
    )

    result = ingestion.ingest(frame)

    assert result.report.rows_read == 14
    assert result.report.dropped == {
        "missing_icao24": 1,
        "invalid_icao24": 2,
        "missing_timestamp": 1,
        "invalid_timestamp": 1,
        "missing_position": 1,
        "invalid_position": 1,
        "position_out_of_range": 1,
    }
    assert result.report.coerced == {"longitude": 1, "heading": 1}
    assert result.report.duplicate_rows == 2
    assert result.report.conflicting_duplicates == 1
    assert result.report.rows_written == 4 == len(result.frame)

    # sorted by aircraft, then time: 4ca1b2 twice, then a835af twice
    assert result.frame["icao24"].tolist() == ["4ca1b2", "4ca1b2", "a835af", "a835af"]
    assert result.frame["latitude"].tolist() == [51.0, 51.0, 51.0, 51.0]
    assert np.isnan(result.frame["heading"].iat[2])
    assert result.frame["velocity"].iat[3] == 900.0          # impossible motion is not dropped here
    assert result.frame["vertical_rate"].iat[3] == 300.0
    assert set(result.frame["data_source"]) == {config.DataSource.REAL_RECORDED.value}


def test_ingestion_maps_opensky_headers_from_csv_and_parquet(tmp_path):
    opensky = pd.DataFrame(
        {
            "time": [1700000000, 1700000001, 1700000002],
            "icao24": ["4ca1b2", "4ca1b2", "4ca1b2"],
            "lat": [51.5, 51.5, 51.5],
            "lon": [-0.5, -0.5, -0.5],
            "velocity": [230.0, None, 230.0],
            "heading": [90.0, 90.0, 90.0],
            "vertrate": [0.0, 0.0, 0.0],
            "callsign": ["BAW1", "BAW1", "BAW1"],
            "onground": [False, False, False],
        }
    )
    for path in (tmp_path / "opensky.csv", tmp_path / "opensky.parquet"):
        if path.suffix == ".csv":
            opensky.to_csv(path, index=False)
        else:
            opensky.to_parquet(path, index=False)

        result = ingestion.ingest(path)

        assert list(result.frame.columns[: len(config.ADSB_COLUMNS)]) == list(config.ADSB_COLUMNS)
        assert result.frame["latitude"].tolist() == [51.5, 51.5, 51.5]
        assert str(result.frame["timestamp"].dtype) == "datetime64[ns, UTC]"
        assert result.frame["timestamp"].iat[0] == pd.Timestamp("2023-11-14T22:13:20Z")
        assert result.frame["callsign"].tolist() == ["BAW1"] * 3      # unknown columns are kept
        assert np.isnan(result.frame["velocity"].iat[1])              # a missing optional value stays NaN


def test_ingestion_reads_opensky_states_json(tmp_path):
    path = tmp_path / "states.json"
    path.write_text(
        json.dumps(
            {
                "time": 1700000000,
                "states": [
                    ["4ca1b2", "BAW123  ", "United Kingdom", 1700000000, 1700000000, -0.5, 51.5,
                     10058.4, False, 230.0, 90.5, 0.0, None, 10500.0, "7370", False, 0],
                    ["a835af", None, "Germany", None, 1700000000, 10.0, 50.0, None, False, None,
                     None, None, None, None, None, False, 0],
                ],
            }
        ),
        encoding="utf-8",
    )

    frame = ingestion.ingest(path).frame

    assert len(frame) == 2
    assert frame["latitude"].tolist() == [51.5, 50.0]
    assert frame["longitude"].tolist() == [-0.5, 10.0]
    assert frame["altitude"].tolist()[0] == pytest.approx(10058.4)
    assert np.isnan(frame["altitude"].iat[1])
    assert frame["timestamp"].eq(pd.Timestamp("2023-11-14T22:13:20Z")).all()  # no position time: the response time
    assert frame["onground"].tolist() == [False, False]


@pytest.mark.parametrize(
    "value",
    [
        int(pd.Timestamp("2026-03-02T12:00:00Z").timestamp()),
        int(pd.Timestamp("2026-03-02T12:00:00Z").timestamp()) * 1000,
        "2026-03-02T12:00:00Z",
        "2026-03-02 12:00:00",
        "2026-03-02 14:00:00+02:00",
        "2026-03-02 12:00:00.000 UTC",
        pd.Timestamp("2026-03-02T12:00:00Z"),
        pd.Timestamp("2026-03-02T12:00:00Z").tz_convert("Asia/Dubai"),
    ],
    ids=["epoch-seconds", "epoch-milliseconds", "iso-utc", "naive", "offset", "utc-suffix", "datetime", "datetime-other-zone"],
)
def test_ingestion_accepts_every_common_timestamp_format(value):
    frame = pd.DataFrame([{"icao24": "4ca1b2", "latitude": 51.0, "longitude": -0.5, "timestamp": value}])

    stamps = ingestion.ingest(frame).frame["timestamp"]

    assert stamps.iat[0] == pd.Timestamp("2026-03-02T12:00:00Z")
    assert str(stamps.dtype) == "datetime64[ns, UTC]"


def test_ingestion_tags_provenance_explicitly():
    frame = straight_track(messages=3).drop(columns="data_source")
    assert set(ingestion.ingest(frame).frame["data_source"]) == {config.DataSource.REAL_RECORDED.value}

    frame["data_source"] = config.DataSource.SIMULATED_CLEAN.value
    assert set(ingestion.ingest(frame).frame["data_source"]) == {config.DataSource.SIMULATED_CLEAN.value}

    masked = ingestion.ingest(frame, attack_mask=[True, False, False]).frame
    assert masked["data_source"].tolist() == [
        config.DataSource.SIMULATED_ATTACK.value, config.DataSource.SIMULATED_CLEAN.value, config.DataSource.SIMULATED_CLEAN.value
    ]

    frame["data_source"] = "unknown"
    with pytest.raises(ValueError, match="unknown data_source tags"):
        ingestion.ingest(frame)
    with pytest.raises(ValueError, match="unknown data source"):
        ingestion.ingest(frame.drop(columns="data_source"), default_data_source="recorded")


def test_ingestion_assigns_missing_regions_and_flight_dates():
    frame = pd.DataFrame(
        {
            "icao24": ["4ca1b2"] * 4,
            "timestamp": pd.to_datetime(
                ["2026-03-02T23:30:00Z", "2026-03-03T01:00:00Z", "2026-03-03T01:00:01Z", "2026-03-03T01:00:02Z"]
            ),
            "latitude": [51.5, 40.7, 0.0, 51.5],
            "longitude": [-0.1, -74.0, 20.0, -0.1],
            "region": [None, None, None, "custom"],   # the last tag is kept although the position says otherwise
        }
    )

    result = ingestion.ingest(frame).frame

    assert result["region"].tolist() == ["london_tma", "new_york", "cell_+00_+004", "custom"]  # 5-degree cell indices
    assert result["flight_date"].tolist() == ["2026-03-02", "2026-03-03", "2026-03-03", "2026-03-03"]


def test_ingestion_requires_the_state_vector_columns():
    with pytest.raises(ingestion.SchemaError, match="latitude"):
        ingestion.ingest(straight_track(messages=3).drop(columns="latitude"))


def test_ingestion_adds_missing_optional_columns():
    frame = pd.DataFrame({"icao24": ["4ca1b2"], "timestamp": [START], "latitude": [51.0], "longitude": [-0.5]})

    result = ingestion.ingest(frame)

    assert result.report.added_columns == ("altitude", "velocity", "heading", "vertical_rate")
    assert result.report.dropped == {} and result.report.coerced == {}
    assert result.frame[list(config.ADSB_COLUMNS)].notna().sum().tolist() == [1, 1, 1, 1, 0, 0, 0, 0]


def test_ingestion_output_round_trips_through_parquet(tmp_path):
    path = tmp_path / "clean.parquet"
    clean = ingestion.ingest(straight_track(messages=5)).frame
    ingestion.write_parquet(clean, path)
    restored = pd.read_parquet(path)

    pd.testing.assert_frame_equal(restored, clean)
    for field in config.STATE_VECTOR_SCHEMA:
        assert str(restored[field.name].dtype) == field.dtype


def test_ingestion_command_line_writes_parquet_and_a_report(tmp_path):
    source = tmp_path / "raw.csv"
    straight_track(messages=4).to_csv(source, index=False)
    output = tmp_path / "nested" / "clean.parquet"

    assert ingestion.main(["--input", str(source), "--output", str(output)]) == 0

    report = json.loads((tmp_path / "nested" / "clean.report.json").read_text(encoding="utf-8"))
    assert report["rows_read"] == report["rows_written"] == 4
    assert len(pd.read_parquet(output)) == 4


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_aircraft_leaks_between_splits(clean_sample, tmp_path, strategy):
    assignment = splits.assign_splits(clean_sample, strategy)
    manifest = splits.write_splits(clean_sample, tmp_path, strategy)
    restored = splits.load_splits(tmp_path)

    splits.assert_no_leakage(restored, strategy)
    identities = {name: set(part["icao24"]) for name, part in restored.items()}
    assert not identities["train"] & identities["val"]
    assert not identities["train"] & identities["test"]
    assert not identities["val"] & identities["test"]

    # every input row is written to exactly one split or counted as excluded
    for name, part in restored.items():
        assert len(part) == int((assignment == name).sum()) == manifest["splits"][name]["rows"]
    assert sum(len(part) for part in restored.values()) + int((assignment == splits.EXCLUDED).sum()) == len(clean_sample)
    assert manifest["splits"]["train"]["aircraft"] == len(identities["train"])


def test_cross_region_holds_out_whole_regions(clean_sample, tmp_path):
    parts = splits.write_splits(clean_sample, tmp_path, config.SplitStrategy.CROSS_REGION)["splits"]

    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(parts[first]["regions"]) & set(parts[second]["regions"])
    assert len(parts["val"]["regions"]) == len(parts["test"]["regions"]) == 1
    assert parts["train"]["rows"] > parts["val"]["rows"] and parts["train"]["rows"] > parts["test"]["rows"]
    assert parts["train"]["rows"] / len(clean_sample) > 0.6


def test_cross_time_holds_out_whole_days(clean_sample, tmp_path):
    parts = splits.write_splits(clean_sample, tmp_path, config.SplitStrategy.CROSS_TIME)["splits"]

    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(parts[first]["flight_dates"]) & set(parts[second]["flight_dates"])
    assert len(parts["val"]["flight_dates"]) == len(parts["test"]["flight_dates"]) == 1


def test_splits_are_deterministic_for_a_seed(clean_sample):
    first = splits.assign_splits(clean_sample, config.SplitStrategy.FLIGHT, SEED)
    second = splits.assign_splits(clean_sample, config.SplitStrategy.FLIGHT, SEED)
    other = splits.assign_splits(clean_sample, config.SplitStrategy.FLIGHT, SEED + 1)

    assert first.equals(second)
    assert not first.equals(other)


def test_flight_split_gives_every_split_a_share_of_every_region():
    frame = regular_frame()
    assignment = splits.assign_splits(frame, config.SplitStrategy.FLIGHT)
    shares = pd.crosstab(assignment, frame[config.REGION_COLUMN], normalize="columns")

    assert (shares.loc["train"] > 0.5).all() and (shares.loc["train"] < 0.9).all()
    assert (shares.loc["val"] > 0.05).all() and (shares.loc["test"] > 0.05).all()


def test_held_out_strategies_pick_the_groups_closest_to_the_target(tmp_path):
    frame = regular_frame()
    manifest = splits.write_splits(frame, tmp_path, config.SplitStrategy.CROSS_REGION)
    parts = manifest["splits"]

    assert {parts["val"]["regions"][0], parts["test"]["regions"][0]} == {"new_york", "frankfurt"}
    assert parts["val"]["rows"] == parts["test"]["rows"] == 24 * 200
    assert parts["train"]["regions"] == ["dubai", "london_tma", "singapore"]
    assert parts["train"]["rows"] == 8800 + 6000 + 5760
    assert manifest["excluded_rows"] == 800           # the wanderers' rows inside the held-out region
    assert manifest["fractions_actual"]["train"] > 0.65


def test_held_out_strategies_exclude_rows_of_training_aircraft():
    frame = regular_frame()
    regions = frame.groupby("icao24")[config.REGION_COLUMN].agg(set)
    dates = frame.groupby("icao24")[config.FLIGHT_DATE_COLUMN].agg(set)
    wanderers = set(regions.index[regions.map(len) > 1])
    every_day = set(dates.index[dates.map(len) == 6])
    assert len(wanderers) == 8 and len(every_day) == 1

    for strategy, straddlers in ((config.SplitStrategy.CROSS_REGION, wanderers), (config.SplitStrategy.CROSS_TIME, every_day)):
        assignment = splits.assign_splits(frame, strategy)
        held_out = frame.loc[assignment.isin(["val", "test"])]
        training = frame.loc[assignment == "train"]
        excluded = frame.loc[assignment == splits.EXCLUDED]

        assert set(excluded["icao24"]) == straddlers       # only these aircraft lose rows ...
        assert straddlers <= set(training["icao24"])       # ... and keep the rest with training
        assert not set(held_out["icao24"]) & set(training["icao24"])
        key = config.REGION_COLUMN if strategy is config.SplitStrategy.CROSS_REGION else config.FLIGHT_DATE_COLUMN
        assert set(excluded[key]) <= set(held_out[key])    # only rows inside held-out groups go
        splits.assert_no_leakage({"train": training, "val": held_out}, strategy)


def test_leakage_check_detects_an_injected_leak(clean_sample, tmp_path):
    splits.write_splits(clean_sample, tmp_path, config.SplitStrategy.FLIGHT)
    parts = splits.load_splits(tmp_path)

    stowaway = parts["train"]["icao24"].iat[0]
    parts["test"] = pd.concat([parts["test"], parts["train"].loc[parts["train"]["icao24"] == stowaway]])

    with pytest.raises(splits.LeakageError, match=stowaway):
        splits.assert_no_leakage(parts, config.SplitStrategy.FLIGHT)


def test_split_manifest_records_the_assignment(clean_sample, tmp_path):
    source = tmp_path / "source.parquet"
    ingestion.write_parquet(clean_sample, source)

    manifest = splits.write_splits(clean_sample, tmp_path / "flight", config.SplitStrategy.FLIGHT, source=source)

    stored = splits.read_manifest(tmp_path / "flight")
    assert stored == manifest
    assert stored["strategy"] == "flight" and stored["seed"] == SEED
    assert stored["exclusive_keys"] == ["icao24"]
    assert stored["source"] == {"file": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "rows": len(clean_sample)}
    assert sum(part["rows"] for part in stored["splits"].values()) == len(clean_sample)
    assert stored["banner"] == config.SAFETY_BANNER
    assert sum(stored["fractions_actual"].values()) == pytest.approx(1.0)
    assert set(stored["environment"]) == {"python", "numpy", "pandas", "pyarrow"}


def test_held_out_strategies_need_three_groups():
    two_regions = straight_track(messages=40)
    two_regions["region"] = ["london_tma"] * 20 + ["dubai"] * 20
    two_regions = ingestion.ingest(two_regions).frame
    one_day = ingestion.ingest(straight_track(messages=40)).frame

    with pytest.raises(ValueError, match="at least three"):
        splits.assign_splits(two_regions, config.SplitStrategy.CROSS_REGION)
    with pytest.raises(ValueError, match="at least three"):
        splits.assign_splits(one_day, config.SplitStrategy.CROSS_TIME)


def test_split_command_line_writes_every_strategy(clean_sample, tmp_path, capsys):
    source = tmp_path / "clean.parquet"
    ingestion.write_parquet(clean_sample, source)

    assert splits.main(["--input", str(source), "--output", str(tmp_path / "splits")]) == 0

    for strategy in config.SplitStrategy:
        assert (tmp_path / "splits" / strategy.value / "train.parquet").is_file()
        assert (tmp_path / "splits" / strategy.value / "manifest.json").is_file()
    assert "excluded 0" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Real datasets: OpenSky, Mendeley, TEXBAT and OAKBAT
# ---------------------------------------------------------------------------


SEED = 42
REPO = Path(__file__).resolve().parents[1]
REAL = config.DataSource.REAL_RECORDED.value
ATTACK = config.DataSource.SIMULATED_ATTACK.value

# ---------------------------------------------------------------------------
# Finding the files
# ---------------------------------------------------------------------------


def test_discover_lists_supported_files_with_hashes_and_skips_the_rest(tmp_path):
    expected = {
        "opensky/a.csv": b"time,icao24\n1,41a992\n", "mendeley/b.parquet": b"PAR1",
        "texbat/nested/c.json": b"[]", "oakbat/d.pq": b"PAR1",
    }
    for name, payload in expected.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(payload)
    for name in ("opensky/notes.txt", "opensky/.hidden.csv", "texbat/README.md", "oakbat/license.csv", "stray.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("not a dataset file")

    inventory = datasets.discover(tmp_path)

    assert sorted(item.path.relative_to(tmp_path).as_posix() for item in inventory.files) == sorted(expected)
    assert [item.source for item in inventory.files] == list(datasets.SOURCES)  # by source, then file name
    first = inventory.files[0]
    assert first.source == "opensky" and first.path == tmp_path / "opensky" / "a.csv"
    payload = expected["opensky/a.csv"]
    assert first.sha256 == hashlib.sha256(payload).hexdigest() and first.size_bytes == len(payload)
    assert inventory.as_dict()["files"][0]["sha256"] == first.sha256
    assert not inventory.is_empty
    assert datasets.discover(tmp_path / "nowhere").is_empty
    assert datasets.discover(tmp_path / "nowhere").files == ()


def test_discover_defaults_to_the_configured_raw_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.config, "DATA", config.DataLayout.under(tmp_path))
    write_opensky(tmp_path / "raw", _track("41a992", pd.Timestamp("2024-06-10T12:00:00Z"), 3))

    found = datasets.discover()
    assert [item.source for item in found.files] == ["opensky"] and found.root == tmp_path / "raw"


# ---------------------------------------------------------------------------
# ADS-B state vectors
# ---------------------------------------------------------------------------


def test_an_opensky_export_is_imported_as_recorded_with_the_trino_columns(tmp_path, sample):
    _, clean = sample
    write_opensky(tmp_path, clean)

    imported = datasets.load(tmp_path)

    frame = imported.adsb.clean
    assert len(imported.adsb.attacked) == 0
    assert set(frame["data_source"]) == {REAL} and set(frame["label"]) == {0} and set(frame["attack_type"]) == {""}
    # ``time`` has one-second resolution, as OpenSky's does: messages of one aircraft within the
    # same second are one state vector, so the stand-in's sub-second messages collapse
    source = opensky_export(clean).assign(timestamp=lambda table: pd.to_datetime(table["time"], unit="s", utc=True))
    keys = ["icao24", "timestamp"]
    assert len(frame) == len(source.drop_duplicates(keys)) < len(source)
    paired = frame.merge(source.drop_duplicates(keys), on=keys, suffixes=("", "_source"))
    assert len(paired) == len(frame)  # every state vector of the export survived
    for canonical, origin in (("altitude", "baroaltitude"), ("velocity", "velocity_source"), ("heading", "heading_source"),
                              ("vertical_rate", "vertrate"), ("latitude", "lat"), ("longitude", "lon")):
        assert np.allclose(paired[canonical], paired[origin], equal_nan=True), canonical  # blank stays blank
    assert not np.allclose(paired["altitude"], paired["geoaltitude"], equal_nan=True)  # the barometric altitude was taken
    assert {"callsign", "squawk", "onground", "geoaltitude"} <= set(frame.columns)  # the rest rides along untouched
    entry = imported.adsb.report["files"][0]
    assert (entry["source"], entry["file"]) == ("opensky", "europe_hours.csv")
    assert entry["rows"] == len(opensky_export(clean)) and entry["recorded_rows"] == len(frame)
    assert entry["injected_rows"] == 0 and entry["left_out"] == {}
    assert entry["sha256"] == datasets.sha256_of(tmp_path / "opensky" / "europe_hours.csv")
    assert imported.adsb.report["provenance"] == {"recorded": "real_recorded", "injected": "simulated_attack"}


def test_mendeley_labels_map_to_families_and_velocity_drift_is_left_out(tmp_path, sample):
    _, clean = sample
    identity = clean["icao24"].iloc[0]
    table = write_mendeley(tmp_path, identity, clean)

    imported = datasets.load(tmp_path)
    injected, report = imported.adsb.attacked, imported.adsb.report
    by_label = {label: part for label, part in table.groupby("Label")}
    expected = {"drift": messages_surviving(by_label[1]), "ghost": messages_surviving(by_label[2])}

    assert report["injected_by_family"] == expected  # 1 path modification -> drift, 2 -> ghost
    assert set(injected["data_source"]) == {ATTACK}
    assert set(injected.loc[injected["attack_type"] == "drift", "label"]) == {int(config.TrackLabel.DRIFT)}
    assert set(injected.loc[injected["attack_type"] == "ghost", "label"]) == {int(config.TrackLabel.GHOST)}
    assert set(injected.loc[injected["attack_type"] == "ghost", "icao24"]) == {"c0ffee"}
    assert report["left_out_rows"] == {"label 3 (no SkyShield family)": 150}
    assert set(imported.adsb.clean["data_source"]) == {REAL} and set(imported.adsb.clean["label"]) == {0}
    # a blank label is legitimate: the twenty unlabelled rows count as recorded
    entry = next(item for item in report["files"] if item["source"] == "mendeley")
    assert entry["rows"] == len(table) and entry["injected_rows"] == sum(expected.values())
    assert entry["left_out"] == {"label 3 (no SkyShield family)": 150}


def test_an_injected_row_takes_the_place_of_the_message_it_falsifies(tmp_path, sample):
    _, clean = sample
    write_opensky(tmp_path, clean)
    identity = clean["icao24"].iloc[0]
    write_mendeley(tmp_path, identity, clean)
    falsified = pd.read_csv(tmp_path / "mendeley" / "adsb_injection.csv").query("Label == 1")
    keys = ["icao24", "timestamp"]

    imported = datasets.load(tmp_path)

    colliding = pd.MultiIndex.from_arrays(
        [falsified["icao24"].to_numpy(), pd.to_datetime(falsified["time"], unit="s", utc=True).to_numpy()])
    recorded = pd.MultiIndex.from_frame(imported.adsb.clean[keys])
    injected = pd.MultiIndex.from_frame(imported.adsb.attacked[keys])
    assert colliding.isin(injected).all() and not colliding.isin(recorded).any()  # once, as the falsified message
    assert imported.adsb.report["replaced_recorded_rows"] == len(colliding.unique()) == messages_surviving(falsified)
    combined = pd.concat([imported.adsb.clean, imported.adsb.attacked], ignore_index=True)
    assert not combined.duplicated(keys).any(), "window building needs unique aircraft-timestamp keys"
    ghosts = imported.adsb.attacked[imported.adsb.attacked["attack_type"] == "ghost"]
    assert len(ghosts) == imported.adsb.report["injected_by_family"]["ghost"]
    assert not pd.MultiIndex.from_frame(ghosts[keys]).isin(recorded).any()  # another identity replaces nothing


def test_a_label_map_override_decides_what_an_external_label_means(tmp_path, sample):
    _, clean = sample
    write_mendeley(tmp_path, clean["icao24"].iloc[0], clean)

    default = datasets.load(tmp_path).adsb
    remapped = datasets.load(tmp_path, label_map={**datasets.MENDELEY_LABELS, 3: config.AttackType.DRIFT}).adsb

    assert default.report["left_out_rows"] == {"label 3 (no SkyShield family)": 150}
    assert remapped.report["left_out_rows"] == {}
    # the 150 velocity-drift rows falsify the same 150 messages as the path modification
    assert remapped.report["injected_by_family"]["drift"] == default.report["injected_by_family"]["drift"]
    assert remapped.report["replaced_recorded_rows"] == default.report["replaced_recorded_rows"]


def test_a_family_column_names_skyshield_families_and_unknown_names_are_left_out(tmp_path):
    track = _track("41a992", pd.Timestamp("2024-06-10T12:00:00Z"), 4)
    table = opensky_export(track)
    table["attack_type"] = ["", "drift", "GHOST", "velocity_drift"]  # family names, in any case
    (tmp_path / "mendeley").mkdir()
    table.to_csv(tmp_path / "mendeley" / "families.csv", index=False)

    imported = datasets.load(tmp_path).adsb

    assert imported.report["injected_by_family"] == {"drift": 1, "ghost": 1}
    assert imported.report["left_out_rows"] == {"unknown family 'velocity_drift'": 1}
    assert len(imported.clean) == 1 and imported.report["replaced_recorded_rows"] == 0


def test_a_file_must_not_carry_both_a_label_and_a_family_column(tmp_path):
    table = opensky_export(_track("41a992", pd.Timestamp("2024-06-10T12:00:00Z"), 3))
    table["Label"], table["attack_type"] = [0, 1, 0], ["", "", ""]
    (tmp_path / "mendeley").mkdir()
    table.to_csv(tmp_path / "mendeley" / "both.csv", index=False)

    with pytest.raises(ValueError, match="both a label column"):
        datasets.load(tmp_path)


def test_an_attack_whose_family_is_not_given_is_left_out(tmp_path):
    codes, left_out = datasets._codes_from_labels(pd.Series([0, True, False, np.nan, "x", 2]), datasets.MENDELEY_LABELS)

    assert codes.tolist() == [0, -1, 0, 0, -1, int(config.TrackLabel.GHOST)]
    assert left_out == {"attack without a family": 1, "unparseable label 'x'": 1}
    codes, left_out = datasets._codes_from_families(pd.Series(["ghost", "icao-spoofing", "", None, "jamming"]))
    assert codes.tolist() == [int(config.TrackLabel.GHOST), int(config.TrackLabel.ICAO_SPOOFING), 0, 0, -1]
    assert left_out == {"unknown family 'jamming'": 1}


def test_overlapping_exports_do_not_double_their_rows(tmp_path, sample):
    _, clean = sample
    write_opensky(tmp_path, clean, "part_one.csv")
    once = datasets.load(tmp_path).adsb.clean
    write_opensky(tmp_path, clean, "part_two.csv")

    twice = datasets.load(tmp_path).adsb

    assert len(twice.report["files"]) == 2
    assert len(twice.clean) == len(once)


def test_timestamps_in_seconds_milliseconds_microseconds_and_nanoseconds_agree():
    moment = pd.Timestamp("2024-06-10 12:00:00", tz="UTC")
    seconds = int(moment.timestamp())
    for scale in (1, 1_000, 1_000_000, 1_000_000_000):
        for dtype in ("int64", "float64"):
            parsed = ingestion.utc_timestamps(pd.Series([seconds * scale, 0], dtype=dtype))
            assert parsed.iloc[0] == moment and parsed.iloc[1] == pd.Timestamp("1970-01-01", tz="UTC"), (scale, dtype)
    assert ingestion.utc_timestamps(pd.Series([seconds, None], dtype="float64")).isna().tolist() == [False, True]
    # integers convert exactly, to the nanosecond, whatever the unit
    anchor = pd.Timestamp("1970-01-01", tz="UTC")
    for text in ("2026-03-02 15:54:17.929123456", "2026-03-02 15:54:17.929000", "2026-03-02 15:54:17"):
        exact = pd.Timestamp(text, tz="UTC")
        nanoseconds = exact.value - anchor.value
        for unit, factor in (("s", 10**9), ("ms", 10**6), ("us", 10**3), ("ns", 1)):
            if nanoseconds % factor == 0:
                assert ingestion.utc_timestamps(pd.Series([nanoseconds // factor], dtype="int64")).iloc[0] == exact, (text, unit)
    assert ingestion.utc_timestamps(pd.Series([1718000000.5])).iloc[0] == pd.Timestamp("2024-06-10 06:13:20.5", tz="UTC")
    text = ingestion.utc_timestamps(pd.Series(["2024-06-10T12:00:00Z", "2024-06-10 14:00:00+02:00"]))
    assert (text == moment).all()


def test_a_nanosecond_timestamp_column_round_trips(tmp_path, sample):
    _, clean = sample
    head = clean.head(200)
    table = opensky_export(head)
    table["time"] = table["time"] * 1_000_000_000  # a pandas datetime column saved as integers
    (tmp_path / "opensky").mkdir()
    table.to_csv(tmp_path / "opensky" / "ns.csv", index=False)

    recorded = datasets.load(tmp_path).adsb.clean

    # whole seconds came out of the nanosecond column, exactly as exported
    expected = pd.to_datetime(opensky_export(head)["time"], unit="s", utc=True).drop_duplicates().sort_values()
    assert recorded["timestamp"].tolist() == expected.tolist()


# ---------------------------------------------------------------------------
# GNSS tracking features
# ---------------------------------------------------------------------------


def _file(path: Path) -> datasets.SourceFile:
    return datasets.SourceFile(path.parent.name, path, datasets.sha256_of(path), path.stat().st_size)


def test_a_tracking_export_is_read_with_its_aliases_and_epoch_microseconds(tmp_path, sample):
    records = sample[0].gnss
    write_gnss_battery(tmp_path, "texbat", records)

    batteries = datasets.load(tmp_path).gnss
    battery = batteries["texbat"]

    assert list(batteries) == ["texbat"]
    assert set(battery["data_source"]) == {REAL} and set(battery["battery"]) == {"texbat"}
    assert set(battery.columns) >= {"icao24", "timestamp", *gnss_module.GNSS_FEATURES, "is_spoofed", "attack_type"}
    # the files carry no scenario column, so each is one scenario named after the file
    parts = []
    for index, (_, track) in enumerate(records.groupby("icao24")):
        parts.append(track.head(400).assign(icao24=f"scenario_{index:02d}"))
    expected = pd.concat(parts, ignore_index=True)
    paired = battery.merge(expected, on=["icao24", "timestamp"], suffixes=("", "_source"))
    assert len(paired) == len(battery)  # microsecond epochs paired to the nanosecond
    for column in gnss_module.GNSS_FEATURES:
        assert np.allclose(paired[column].astype(float), paired[f"{column}_source"].astype(float)), column
    per_scenario = battery.groupby("icao24")["is_spoofed"].agg(["any", "all"])
    assert per_scenario["any"].sum() == len(per_scenario) // 2  # every other scenario
    assert (per_scenario["any"] & ~per_scenario["all"]).sum() == per_scenario["any"].sum()  # each from its second half on
    assert set(battery.loc[battery["is_spoofed"], "attack_type"]) == {gnss_module.GNSS_SPOOFING}
    assert set(battery.loc[~battery["is_spoofed"], "attack_type"]) == {""}


def test_a_file_without_a_scenario_column_is_one_scenario_named_after_the_file(tmp_path, sample):
    records = sample[0].gnss
    aircraft = records[records["icao24"] == records["icao24"].iloc[0]]
    (tmp_path / "texbat").mkdir()
    tracking_table(aircraft.head(300)).to_csv(tmp_path / "texbat" / "unflagged.csv", index=False)
    with pytest.raises(ValueError, match="is_spoofed"):
        datasets.load_gnss([_file(tmp_path / "texbat" / "unflagged.csv")])

    (tmp_path / "texbat" / "unflagged.csv").unlink()
    for name, start in (("clean_static", 0), ("easy", 300)):
        part = tracking_table(aircraft.iloc[start:start + 150])
        flags = np.zeros(len(part), dtype=bool)
        if name == "easy":  # a recording that starts clean and is spoofed from halfway on
            flags[len(part) // 2:] = True
        part["is_spoofed"] = flags.astype(int)
        part.to_csv(tmp_path / "texbat" / f"{name}.csv", index=False)

    battery = datasets.load_gnss(datasets.discover(tmp_path).files)["texbat"]

    assert set(battery["icao24"]) == {"clean_static", "easy"}  # the scenario is the file's name
    assert battery.groupby("icao24")["is_spoofed"].mean().sort_index().tolist() == [0.0, 0.5]


def test_a_tracking_table_must_name_every_feature(tmp_path, sample):
    (tmp_path / "oakbat").mkdir()
    part = tracking_table(sample[0].gnss.head(300)).drop(columns=["clock_bias_m", "agc"])
    part["is_spoofed"] = 0
    part.to_csv(tmp_path / "oakbat" / "scenario.csv", index=False)

    with pytest.raises(ValueError) as failure:
        datasets.load(tmp_path)
    assert "clock_bias_m" in str(failure.value) and "agc" in str(failure.value) and "GNSS_COLUMN_ALIASES" in str(failure.value)


def rewrite_flags(folder: Path, flag) -> None:
    for path in sorted(folder.glob("scenario_*.csv")):
        table = pd.read_csv(path)
        table["is_spoofed"] = flag(table["is_spoofed"].to_numpy())
        table.to_csv(path, index=False)


def test_a_battery_needs_clean_and_spoofed_scenarios_with_both_classes(tmp_path, sample):
    root = tmp_path / "no_spoofed"
    write_gnss_battery(root, "texbat", sample[0].gnss)
    rewrite_flags(root / "texbat", lambda flags: np.zeros(len(flags), dtype=int))
    with pytest.raises(ValueError, match="needs clean and spoofed scenarios.*found 0 spoofed"):
        datasets.load(root)

    rewrite_flags(root / "texbat", lambda flags: np.ones(len(flags), dtype=int))
    with pytest.raises(ValueError, match="needs clean and spoofed scenarios.*spoofed of 15"):
        datasets.load(root)

    # whole scenarios that are only clean or only spoofed: nothing for a held-out fold to score
    whole = tmp_path / "whole_scenarios"
    write_gnss_battery(whole, "texbat", sample[0].gnss, mixed=False)
    with pytest.raises(ValueError, match="both clean and spoofed epochs"):
        datasets.load(whole)


def test_spoofing_flags_are_read_from_numbers_or_words_and_blanks_are_an_error():
    flags = pd.Series([1, 0, "spoofed", "clean", "TRUE", "false", "n", "yes"])
    assert datasets._spoofed_flags(flags, "x.csv").tolist() == [True, False, True, False, True, False, False, True]
    with pytest.raises(ValueError, match="is_spoofed"):
        datasets._spoofed_flags(pd.Series([1, "maybe"]), "x.csv")
    with pytest.raises(ValueError, match="is_spoofed"):
        datasets._spoofed_flags(pd.Series([1, None], dtype="object"), "x.csv")


# ---------------------------------------------------------------------------
# What the detectors can use
# ---------------------------------------------------------------------------


def test_survey_counts_an_aircraft_by_its_longest_run_not_its_total(tmp_path):
    start = pd.Timestamp("2024-06-10T12:00:00Z")
    continuous = _track("41a992", start, 100)
    broken = pd.concat([_track("2147c9", start, 20), _track("2147c9", start + pd.Timedelta(hours=1), 20)], ignore_index=True)
    frame = pd.concat([continuous, broken], ignore_index=True)

    stats = datasets.survey(frame, window_size=30, min_track_messages=50)

    assert stats["aircraft"] == 2 and stats["rows"] == 140 and stats["longest_run_messages"] == 100
    assert stats["aircraft_with_windows"] == 1 and stats["aircraft_long_enough"] == 1
    assert stats["window_size"] == 30 and stats["min_track_messages"] == 50
    empty = datasets.survey(frame.iloc[:0], window_size=30, min_track_messages=50)
    assert empty["rows"] == 0 and empty["aircraft_with_windows"] == 0


def test_usability_names_the_fatal_and_the_skipped_reasons():
    good = {"rows": 10, "aircraft_with_windows": 10, "aircraft_long_enough": 8, "regions": 5, "flight_dates": 3,
            "window_size": 30, "min_track_messages": 280, "longest_run_messages": 900}
    assert datasets.usability(good, attacks_per_family=2) == ([], [])
    fatal, warnings = datasets.usability({**good, "rows": 0, "aircraft_with_windows": 0, "aircraft_long_enough": 0}, attacks_per_family=2)
    assert len(fatal) == 2 and "produced no rows" in fatal[0] and "needs 8 aircraft" in fatal[1] and warnings == []
    fatal, _ = datasets.usability({**good, "aircraft_with_windows": 0}, attacks_per_family=2)
    assert len(fatal) == 1 and "no aircraft delivered 30 messages without a coverage gap (longest run: 900)" in fatal[0]
    fatal, warnings = datasets.usability({**good, "aircraft_long_enough": 3, "regions": 1, "flight_dates": 2}, attacks_per_family=2)
    assert len(fatal) == 1 and "needs 8 aircraft with at least 280 messages" in fatal[0] and "--min-track-messages" in fatal[0]
    assert len(warnings) == 2 and "cross-region" in warnings[0] and "cross-time" in warnings[1]


def test_a_simulated_receiver_pairs_every_recorded_message(sample):
    _, clean = sample
    head = clean[clean["icao24"] == clean["icao24"].iloc[0]].head(300)

    reference = datasets.gnss_reference(head, seed=SEED)

    assert len(reference) == len(head) and set(reference["data_source"]) == {config.DataSource.SIMULATED_CLEAN.value}
    assert len(reference.merge(head, on=["icao24", "timestamp"])) == len(head)
    assert datasets.gnss_reference(head, seed=SEED).equals(reference)  # deterministic for a seed
    assert list(reference.columns) == list(generator.GNSS_COLUMNS)
    assert datasets.gnss_reference(head.iloc[:0]).empty


def test_the_report_lists_every_imported_file_with_its_hash(raw_dir):
    report = datasets.load(raw_dir).report()

    files = report["files"]
    assert {item["source"] for item in files} == set(datasets.SOURCES)
    assert all(len(item["sha256"]) == 64 and item["bytes"] > 0 for item in files)
    assert report["adsb"]["recorded_aircraft"] > 0 and report["adsb"]["provenance"]["recorded"] == "real_recorded"
    assert set(report["gnss"]) == {"texbat", "oakbat"}
    assert report["gnss"]["texbat"]["spoofed_scenarios"] > 0 and report["gnss"]["oakbat"]["records"] > 0


def test_the_survey_command_says_what_was_found_and_whether_it_can_be_used(raw_dir, tmp_path, capsys):
    assert datasets.main(["--raw-dir", str(raw_dir), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dataset"] == "real" and report["fatal"] == [] and report["warnings"] == []
    assert report["survey"]["aircraft"] > 0 and set(report["gnss"]) == {"texbat", "oakbat"}

    assert datasets.main(["--raw-dir", str(raw_dir)]) == 0
    summary = capsys.readouterr().out
    assert config.SAFETY_BANNER in summary and "opensky/" in summary and "GNSS battery oakbat" in summary
    assert "the experiment harness would run on: the imported flights" in summary

    # nothing found is not an error: the harness falls back to the bootstrap sample
    assert datasets.main(["--raw-dir", str(tmp_path)]) == 0
    summary = capsys.readouterr().out
    assert "no real-data files" in summary and "the bootstrap sample" in summary

    # a capture too small for the attack simulator is refused, with every reason (one short track: none long enough)
    write_opensky(tmp_path, _track("4caf12", pd.Timestamp("2024-05-01T12:00:00Z"), 40))
    assert datasets.main(["--raw-dir", str(tmp_path)]) == 1
    summary = capsys.readouterr().out
    assert "cannot run: the attack simulator needs" in summary and "found 0:" in summary

    with pytest.raises(SystemExit) as stopped:
        datasets.main(["--raw-dir", str(tmp_path), "--dataset", "bootstrap", "--label-map", "drift"])
    assert stopped.value.code == 2 and "LABEL=FAMILY" in capsys.readouterr().err



# ---------------------------------------------------------------------------
# The sample files' contract, deduplication and the software-only guardrail
# ---------------------------------------------------------------------------

CONTRACT_COLUMNS = ("icao24", "timestamp", "latitude", "longitude", "altitude", "velocity", "heading",
                    "vertical_rate", "region", "data_source")
#: Libraries that drive a radio receiver or transmitter. SkyShield is software
#: simulation only (PRD section 2.1): no module may import one.
REPO = Path(__file__).resolve().parents[1]
RADIO_LIBRARIES = ("pyrtlsdr", "rtlsdr", "hackrf", "uhd", "gnuradio", "limesdr", "bladerf", "soapy", "airspy")


def test_generator_writes_adsb_and_gnss_parquet_with_the_contract_columns(tmp_path, small_sample):
    manifest = generator.write(small_sample.generated, tmp_path)

    adsb = pd.read_parquet(tmp_path / generator.ADSB_FILE)
    gnss = pd.read_parquet(tmp_path / generator.GNSS_FILE)
    assert set(CONTRACT_COLUMNS) <= set(adsb.columns) == set(manifest["adsb_columns"])
    assert {"icao24", "timestamp", "region", "data_source", *gnss_module.GNSS_FEATURES} <= set(gnss.columns)
    assert len(adsb) == len(small_sample.generated.adsb) and len(gnss) == len(small_sample.generated.gnss)
    assert set(adsb["data_source"]) == {config.DataSource.SIMULATED_CLEAN.value}
    assert set(gnss["data_source"]) == {config.DataSource.SIMULATED_CLEAN.value}
    malformed = ~adsb["icao24"].astype("str").str.fullmatch("[0-9a-f]{6}")
    assert malformed.sum() <= manifest["corrupted_rows"]  # only the generator's deliberate corrupt rows
    assert small_sample.clean["icao24"].str.fullmatch("[0-9a-f]{6}").all()  # and ingestion rejects those
    assert pd.api.types.is_datetime64_any_dtype(adsb["timestamp"])
    assert set(manifest["files"]) == {"adsb", "gnss"}
    assert all(len(entry["sha256"]) == 64 for entry in manifest["files"].values())


def test_ingestion_deduplicates_overlapping_timestamps_and_counts_conflicts():
    """Two messages of one aircraft at the same instant leave one row; a contradicting copy is counted."""
    frame = straight_track(messages=30)

    identical = ingestion.ingest(pd.concat([frame, frame], ignore_index=True))
    assert len(identical.frame) == 30
    assert identical.report.rows_read == 60 and identical.report.rows_written == 30
    assert identical.report.duplicate_rows == 30 and identical.report.conflicting_duplicates == 0

    moved = frame.assign(latitude=frame["latitude"] + 0.01)
    conflicting = ingestion.ingest(pd.concat([frame, moved], ignore_index=True))
    assert len(conflicting.frame) == 30 and conflicting.report.duplicate_rows == 30
    assert conflicting.report.conflicting_duplicates == 30


def test_no_module_imports_a_radio_library():
    """Software simulation only: the code drives no receiver and no transmitter."""
    imported = set()
    for package in ("ml_pipeline", "backend", "ui", "scripts"):
        for path in (REPO / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0].lower() for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imported.add((node.module or "").split(".")[0].lower())
    assert not set(RADIO_LIBRARIES) & imported, sorted(set(RADIO_LIBRARIES) & imported)
