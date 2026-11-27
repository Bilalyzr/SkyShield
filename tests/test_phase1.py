"""Phase 1: sample generator, ingestion, splitting, features and physics rules."""

from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer

from ml_pipeline import config, features, geo, ingestion, physics, splits
from scripts import generate_sample_data as generator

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
# Helpers and fixtures
# ---------------------------------------------------------------------------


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


@pytest.fixture(scope="module")
def clean_sample(tmp_path_factory) -> pd.DataFrame:
    """The generated sample after a full Parquet round trip through ingestion."""
    directory = tmp_path_factory.mktemp("sample") / "raw"
    generator.write(generator.generate(small_settings()), directory)
    return ingestion.ingest(directory / generator.ADSB_FILE).frame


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
# Features
# ---------------------------------------------------------------------------


def test_kinematics_of_a_straight_level_flight():
    kinematics = features.add_kinematics(straight_track())

    assert kinematics["dt_s"].iloc[1:].tolist() == [1.0] * 59
    assert kinematics["distance_m"].iloc[1:].between(229.99, 230.01).all()
    assert kinematics["implied_speed_mps"].iloc[1:].between(229.99, 230.01).all()
    assert kinematics["speed_mps"].between(229.99, 230.01).all()
    assert kinematics["turn_rate_dps"].abs().dropna().max() < 1e-9
    assert kinematics["abs_turn_rate_dps"].abs().dropna().max() < 1e-9
    assert kinematics["along_accel_mps2"].abs().dropna().max() < 1e-9
    assert kinematics["cross_accel_mps2"].abs().dropna().max() < 1e-9
    assert kinematics["horizontal_accel_mps2"].abs().dropna().max() < 1e-9
    assert kinematics["vertical_rate_delta_mps"].abs().dropna().max() < 1e-9
    assert kinematics["course_track_error_deg"].max() < 0.2
    assert kinematics["segment"].tolist() == [0] * 60


@pytest.mark.parametrize("column", TRANSITION_COLUMNS)
def test_first_message_of_an_aircraft_has_no_transition_values(column):
    kinematics = features.add_kinematics(
        pd.concat([straight_track(messages=5), straight_track(icao24="a835af", messages=5)])
    )

    assert kinematics[column].iloc[[0, 5]].isna().all()                 # first message of each aircraft
    assert kinematics[column].iloc[[2, 3, 4, 7, 8, 9]].notna().all()
    # a difference of two implied speeds needs two transitions
    assert kinematics[column].iloc[[1, 6]].isna().all() == (column == "implied_accel_mps2")


def test_kinematics_measure_a_coordinated_turn():
    kinematics = features.add_kinematics(turning_track(turn_rate=2.0))

    assert kinematics["turn_rate_dps"].iloc[1:].between(1.99, 2.01).all()
    assert kinematics["abs_turn_rate_dps"].iloc[1:].between(1.99, 2.01).all()
    assert kinematics["cross_accel_mps2"].iloc[1:].between(6.9, 7.1).all()   # 200 m/s · 2°/s
    assert kinematics["along_accel_mps2"].abs().dropna().max() < 1e-9


def test_missing_reported_values_fall_back_to_positions():
    track = straight_track(messages=8)
    track.loc[3, "velocity"] = np.nan
    track["vertical_rate"] = np.nan
    track["altitude"] = 10000.0 + 10.0 * np.arange(8)      # climbing at 10 m/s

    kinematics = features.add_kinematics(track, features.WindowConfig(min_implied_vertical_dt_s=1.0))

    assert kinematics["speed_mps"].iat[3] == pytest.approx(230.0, abs=0.01)      # implied by the position
    assert kinematics["vertical_rate_mps"].iloc[1:].between(9.9, 10.1).all()     # implied by the altitude
    assert kinematics["along_accel_mps2"].iloc[[3, 4]].isna().all()               # needs two reported speeds
    assert kinematics["along_accel_mps2"].iloc[[2, 5]].notna().all()
    assert kinematics["cross_accel_mps2"].iat[3] == pytest.approx(0.0, abs=1e-9)  # the turn evidence remains


def test_implied_vertical_rate_needs_a_long_enough_interval():
    climbing = straight_track(messages=8)
    climbing["vertical_rate"] = np.nan
    climbing["altitude"] = 10000.0 + 10.0 * np.arange(8)

    every_second = features.add_kinematics(climbing)
    assert every_second["implied_vertical_rate_mps"].iloc[1:].between(9.9, 10.1).all()   # kept as a feature
    assert every_second["vertical_rate_mps"].isna().all()                              # too short to judge

    slower = climbing.assign(timestamp=pd.Timestamp(START) + pd.to_timedelta(2 * np.arange(8), unit="s"))
    every_two_seconds = features.add_kinematics(slower)
    assert every_two_seconds["vertical_rate_mps"].iloc[1:].between(4.9, 5.1).all()     # 10 m every 2 s


def test_short_transitions_and_slow_flight_are_not_evaluated():
    track = straight_track(messages=6)
    track["timestamp"] = pd.Timestamp(START) + pd.to_timedelta([0.0, 0.2, 1.2, 2.2, 3.2, 4.2], unit="s")
    track.loc[3:, "velocity"] = 5.0
    track.loc[3:, "heading"] = [10.0, 200.0, 130.0]      # a slow aircraft's track angle jitters

    kinematics = features.add_kinematics(track)

    assert kinematics["dt_s"].iat[1] == pytest.approx(0.2)
    assert kinematics["distance_m"].iat[1] == pytest.approx(230.0, abs=0.01)
    assert np.isnan(kinematics["implied_speed_mps"].iat[1])                      # too short to compare positions
    assert kinematics["implied_speed_mps"].iloc[2:].between(229.99, 230.01).all()
    assert np.isnan(kinematics["turn_rate_dps"].iat[1])
    assert kinematics["turn_rate_dps"].iat[2] == pytest.approx(0.0)
    assert kinematics["turn_rate_dps"].iloc[3:].isna().all()                     # below 30 m/s it is noise
    assert kinematics["abs_turn_rate_dps"].iloc[3:].isna().all()


def test_windows_never_span_a_coverage_gap():
    window = features.WindowConfig(window_size=30, stride=5)
    first = straight_track(messages=40)
    second = straight_track(messages=50, start="2026-03-02T12:10:00Z")

    with_gap = features.build_windows(pd.concat([first, second]), window)

    assert len(features.build_windows(straight_track(messages=90), window)) == 13   # (90-30)/5+1
    assert len(with_gap) == 3 + 5                                                 # (40-30)/5+1, then (50-30)/5+1
    assert with_gap.tabular["timestamp"].is_monotonic_increasing
    assert with_gap.tabular["timestamp"].iloc[2] == first["timestamp"].iat[39]
    assert with_gap.tabular["timestamp"].iat[3] == second["timestamp"].iat[29]


def test_window_count_identifiers_and_shapes():
    window = features.WindowConfig(window_size=30, stride=10)
    track = straight_track(messages=100)

    dataset = features.build_windows(track, window)

    assert len(dataset) == 8
    assert dataset.tabular["timestamp"].tolist() == track["timestamp"].iloc[29:100:10].tolist()
    assert dataset.tabular["icao24"].unique().tolist() == ["4ca1b2"]
    assert dataset.tabular["label"].tolist() == [0] * 8
    assert list(dataset.feature_names) == list(features.WINDOW_FEATURES)
    assert len(dataset.feature_names) == 4 * len(features.WINDOW_SERIES)
    assert dataset.sequences.shape == (8, 30, len(features.SEQUENCE_CHANNELS))
    assert dataset.sequences.dtype == np.float32
    assert dataset.tabular["dt_s_mean"].between(0.99, 1.01).all()
    assert dataset.tabular["abs_turn_rate_dps_max"].fillna(0).eq(0).all()


def test_window_features_reflect_what_happened_inside_each_window():
    track = straight_track(messages=100)
    track.loc[49, "vertical_rate"] = 60.0

    dataset = features.build_windows(track, features.WindowConfig(window_size=30, stride=10))

    contains_message_49 = [start <= 49 <= start + 29 for start in range(0, 71, 10)]
    assert dataset.tabular["vertical_rate_mps_max"].round(1).tolist() == [60.0 if inside else 0.0 for inside in contains_message_49]


def test_kinematics_reject_duplicate_timestamps():
    track = straight_track(messages=5)
    with pytest.raises(ValueError, match="deduplicate"):
        features.add_kinematics(pd.concat([track, track.iloc[[2]]]))


def test_scaler_is_fitted_on_training_rows_only(clean_sample):
    window = features.WindowConfig(window_size=30, stride=5)
    assignment = splits.assign_splits(clean_sample, config.SplitStrategy.FLIGHT)
    train = features.build_windows(clean_sample.loc[assignment == "train"], window)
    validation = features.build_windows(clean_sample.loc[assignment == "val"], window)

    scaler = features.FeatureScaler.fit(train)

    train_matrix = train.tabular[list(features.WINDOW_FEATURES)].to_numpy()
    imputed = SimpleImputer(strategy="median").fit_transform(train_matrix)
    np.testing.assert_allclose(scaler.tabular.steps[0][1].statistics_, np.nanmedian(train_matrix, axis=0))
    np.testing.assert_allclose(scaler.tabular.steps[1][1].mean_, imputed.mean(axis=0))
    rows = train.sequences.reshape(-1, train.sequences.shape[-1]).astype("float64")
    imputed_rows = SimpleImputer(strategy="median").fit_transform(rows)
    np.testing.assert_allclose(scaler.sequence.steps[0][1].statistics_, np.nanmedian(rows, axis=0))
    np.testing.assert_allclose(scaler.sequence.steps[1][1].mean_, imputed_rows.mean(axis=0), atol=1e-6)

    # validation rows differ from training rows and must not have moved the statistics
    pooled = np.vstack([train_matrix, validation.tabular[list(features.WINDOW_FEATURES)].to_numpy()])
    assert not np.allclose(np.nanmean(pooled, axis=0), imputed.mean(axis=0), rtol=1e-3)
    assert scaler.fitted_rows == len(train)
    assert not np.allclose(scaler.transform_tabular(validation.tabular).mean(axis=0), 0.0, atol=1e-2)


def test_scaled_outputs_are_complete_and_training_data_is_standardised(clean_sample):
    window = features.WindowConfig(window_size=30, stride=5)
    train = features.build_windows(clean_sample.iloc[:4000], window)
    position_only = clean_sample.iloc[4000:8000].copy()
    one_aircraft = position_only["icao24"].eq(position_only["icao24"].iloc[0])
    position_only.loc[one_aircraft, ["velocity", "heading"]] = np.nan   # an aircraft that reports position only
    other = features.build_windows(position_only, window)
    feature_columns = list(features.WINDOW_FEATURES)
    assert other.tabular[feature_columns].isna().any().any()

    scaler = features.FeatureScaler.fit(train)

    assert np.isfinite(scaler.transform_tabular(other.tabular)).all()      # gaps are imputed, never propagated
    assert np.isfinite(scaler.transform_sequence(other.sequences)).all()
    assert scaler.transform_sequence(train.sequences).dtype == np.float32
    standardised = scaler.transform_tabular(train.tabular)
    varying = train.tabular[feature_columns].to_numpy().std(axis=0) > 0
    assert np.allclose(standardised.mean(axis=0)[varying], 0.0, atol=1e-8)
    assert np.allclose(standardised.std(axis=0)[varying], 1.0, atol=1e-6)


def test_scaler_round_trips_through_joblib(clean_sample, tmp_path):
    window = features.WindowConfig(window_size=30, stride=5)
    train = features.build_windows(clean_sample.iloc[:4000], window)
    other = features.build_windows(clean_sample.iloc[4000:6000], window)
    scaler = features.FeatureScaler.fit(train)

    path = tmp_path / "feature_scaler.joblib"
    scaler.save(path)
    restored = features.FeatureScaler.load(path)

    assert isinstance(joblib.load(path), features.FeatureScaler)
    np.testing.assert_allclose(restored.transform_tabular(other.tabular), scaler.transform_tabular(other.tabular))
    np.testing.assert_array_equal(restored.transform_sequence(other.sequences), scaler.transform_sequence(other.sequences))

    unrelated = tmp_path / "unrelated.joblib"
    joblib.dump({"not": "a scaler"}, unrelated)
    with pytest.raises(TypeError, match="FeatureScaler"):
        features.FeatureScaler.load(unrelated)


def test_windows_round_trip_through_disk(tmp_path):
    window = features.WindowConfig(window_size=30, stride=5)
    dataset = features.build_windows(straight_track(messages=80), window)

    features.save_windows(dataset, tmp_path, "train")
    restored = features.load_windows(tmp_path, "train", window)

    pd.testing.assert_frame_equal(restored.tabular, dataset.tabular)
    np.testing.assert_array_equal(restored.sequences, dataset.sequences)


def test_feature_command_line_fits_the_scaler_on_training_only(clean_sample, tmp_path):
    splits.write_splits(clean_sample, tmp_path / "splits", config.SplitStrategy.FLIGHT)
    scaler_path = tmp_path / "scaler.joblib"

    assert features.main(
        ["--splits", str(tmp_path / "splits"), "--output", str(tmp_path / "features"), "--scaler", str(scaler_path)]
    ) == 0

    manifest = json.loads((tmp_path / "features" / "features_manifest.json").read_text(encoding="utf-8"))
    assert manifest["scaler"] == {"path": str(scaler_path), "fitted_on": "train", "fitted_rows": manifest["splits"]["train"]["windows"]}
    for split in config.Split:
        assert (tmp_path / "features" / f"{split.value}_windows.parquet").is_file()
        assert (tmp_path / "features" / f"{split.value}_sequences.npy").is_file()


# ---------------------------------------------------------------------------
# Physics rules
# ---------------------------------------------------------------------------


def test_limits_are_derived_from_their_load_factors():
    transport, light = physics.get_limits("transport"), physics.get_limits("light")

    assert transport.max_horizontal_acceleration_mps2 == pytest.approx(22.47, abs=0.01)
    assert light.max_horizontal_acceleration_mps2 == pytest.approx(35.96, abs=0.01)
    assert transport.max_turn_rate_dps == pytest.approx(25.75, abs=0.05)
    assert light.max_turn_rate_dps == pytest.approx(68.7, abs=0.05)
    assert transport.max_ground_speed_mps == 400.0 and light.max_ground_speed_mps == 200.0
    # the documented table must stay in step with the code
    for value in ("22.47 m/s²", "35.96 m/s²", "25.7 °/s", "68.7 °/s", "400 m/s", "200 m/s"):
        assert value in physics.__doc__


def test_clean_flight_has_no_violation_and_a_negligible_risk():
    assessment = physics.assess_track(straight_track())

    assert assessment.violations == ()
    assert assessment.rules_triggered == ()
    assert assessment.risk_score < 1e-3
    assert set(assessment.max_excess) == {rule.value for rule in physics.Rule}
    assert all(0.0 <= excess < 1.0 for excess in assessment.max_excess.values())


def test_impossible_position_jump_is_flagged():
    last_of_first_leg = straight_track(messages=30).iloc[-1]
    restart = geo.destination_point(last_of_first_leg["latitude"], last_of_first_leg["longitude"], 90.0, 5230.0)
    track = pd.concat(
        [
            straight_track(messages=30),
            straight_track(messages=30, start="2026-03-02T12:00:30Z", latitude=restart[0], longitude=restart[1]),
        ]
    )

    assessment = physics.assess_track(track)

    assert assessment.rules_triggered == ("position_jump",)
    assert len(assessment.violations) == 1
    violation = assessment.violations[0]
    assert violation.icao24 == "4ca1b2"
    assert violation.timestamp == pd.Timestamp("2026-03-02T12:00:30Z")
    assert violation.observed == pytest.approx(5230.0, abs=1.0)
    assert violation.limit == physics.get_limits().max_ground_speed_mps
    assert violation.excess == pytest.approx(5230.0 / 400.0, abs=0.01)
    assert assessment.risk_score > 0.99


def test_impossible_climb_and_descent_are_flagged():
    climbing = straight_track()
    climbing.loc[20:25, "vertical_rate"] = 80.0
    assessment = physics.assess_track(climbing)
    assert assessment.rules_triggered == ("climb_rate",)
    assert len(assessment.violations) == 6
    assert assessment.violations[0].limit == physics.get_limits().max_climb_rate_mps

    descending = straight_track()
    descending.loc[20:25, "vertical_rate"] = -90.0
    assessment = physics.assess_track(descending)
    assert assessment.rules_triggered == ("descent_rate",)
    assert all(violation.observed == -90.0 for violation in assessment.violations)


def test_impossible_turn_is_flagged():
    track = straight_track()
    for step in range(1, 6):                 # the track angle swings by 40° per message, then holds
        track.loc[19 + step:, "heading"] += 40.0

    assessment = physics.assess_track(track)

    assert assessment.rules_triggered == ("horizontal_acceleration", "turn_rate")
    assert len(assessment.violations) == 10
    assert assessment.max_excess["turn_rate"] == pytest.approx(40.0 / physics.get_limits().max_turn_rate_dps)
    centripetal = 230.0 * 40.0 * np.pi / 180
    assert assessment.max_excess["horizontal_acceleration"] == pytest.approx(centripetal / physics.get_limits().max_horizontal_acceleration_mps2)


def test_impossible_acceleration_is_flagged():
    track = straight_track(speed=200.0)
    track.loc[30:, "velocity"] = 300.0        # 100 m/s² in one second

    assessment = physics.assess_track(track)

    assert assessment.rules_triggered == ("horizontal_acceleration",)
    assert len(assessment.violations) == 1
    assert assessment.violations[0].observed == pytest.approx(100.0)
    assert assessment.risk_score > 0.99


def test_clean_sample_data_breaks_no_rule(clean_sample):
    verdict = physics.assess_windows(features.build_windows(clean_sample).tabular)

    assert len(verdict) > 0
    assert not verdict["physics_violation"].any()
    assert verdict["physics_rules"].eq("").all()
    assert verdict["physics_risk"].between(0.0, 1.0).all()
    assert verdict["physics_risk"].max() < 0.2


def test_window_and_transition_verdicts_agree():
    track = straight_track()
    track.loc[30:, "velocity"] = 300.0
    dataset = features.build_windows(track)

    by_window = physics.assess_windows(dataset.tabular)
    by_transition = physics.assess_track(track)

    assert by_transition.rules_triggered == ("horizontal_acceleration",)
    assert by_window["physics_rules"].eq("horizontal_acceleration").sum() == by_window["physics_violation"].sum() > 0
    flagged_ends = dataset.tabular.loc[by_window["physics_violation"], "timestamp"]
    assert flagged_ends.tolist() == track["timestamp"].iloc[34:60:5].tolist()   # the windows holding message 30


def test_rules_that_cannot_be_evaluated_carry_no_evidence():
    track = straight_track()
    track[["velocity", "heading", "vertical_rate"]] = np.nan

    assessment = physics.assess_track(track)

    assert np.isnan(assessment.max_excess["horizontal_acceleration"])
    assert np.isnan(assessment.max_excess["turn_rate"])
    assert assessment.violations == ()
    assert assessment.risk_score < 1e-3


def test_limits_depend_on_the_aircraft_class():
    fast = straight_track(speed=250.0)

    assert physics.assess_track(fast, aircraft_class="transport").violations == ()
    light = physics.assess_track(fast, aircraft_class="light")
    assert light.rules_triggered == ("position_jump",)
    assert light.risk_score > 0.99
    with pytest.raises(ValueError, match="unknown aircraft class"):
        physics.assess_track(fast, aircraft_class="airship")


def test_risk_score_is_continuous_and_monotonic():
    scores = physics.rule_score(np.array([0.0, 0.5, 0.9, 1.0, 1.1, 2.0, 10.0]))

    assert (np.diff(scores) > 0).all()
    assert ((0.0 <= scores) & (scores <= 1.0)).all()
    assert scores[3] == pytest.approx(0.5)
    assert scores[2] == pytest.approx(0.119, abs=0.002)
    assert scores[4] == pytest.approx(0.881, abs=0.002)
    assert np.isnan(physics.rule_score(np.nan))
    assert physics.combine_rule_scores([0.5, 0.5, 0.0]) == pytest.approx(0.75)
    assert physics.combine_rule_scores([0.5, np.nan]) == pytest.approx(0.5)   # an unevaluated rule adds nothing


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def test_pipeline_end_to_end_from_generator_to_physics(tmp_path):
    raw = tmp_path / "raw"
    generator.write(generator.generate(small_settings(duplicate_rate=0.01, corruption_rate=0.002)), raw)

    result = ingestion.ingest(raw / generator.ADSB_FILE)
    assert result.report.rows_read == (
        result.report.rows_written + sum(result.report.dropped.values()) + result.report.duplicate_rows
    )
    ingestion.write_parquet(result.frame, tmp_path / "clean.parquet")

    splits.write_splits(result.frame, tmp_path / "splits", config.SplitStrategy.FLIGHT)
    parts = splits.load_splits(tmp_path / "splits")

    window = features.WindowConfig(window_size=30, stride=5)
    train = features.build_windows(parts["train"], window)
    test = features.build_windows(parts["test"], window)
    scaler = features.FeatureScaler.fit(train)
    assert np.isfinite(scaler.transform_tabular(test.tabular)).all()

    verdict = physics.assess_windows(test.tabular)
    assert not verdict["physics_violation"].any()
    assert verdict["physics_risk"].between(0.0, 1.0).all()


def test_command_line_pipeline_runs_end_to_end(tmp_path):
    raw, clean, split_dir, feature_dir = (tmp_path / name for name in ("raw", "clean.parquet", "splits", "features"))

    assert generator.main(["--output", str(raw), "--flights-per-cell", "1", "--days", "3"]) == 0
    assert ingestion.main(["--input", str(raw / generator.ADSB_FILE), "--output", str(clean)]) == 0
    assert splits.main(["--input", str(clean), "--output", str(split_dir)]) == 0
    assert features.main(
        ["--splits", str(split_dir / "flight"), "--output", str(feature_dir), "--scaler", str(tmp_path / "scaler.joblib")]
    ) == 0

    assert (raw / generator.GNSS_FILE).is_file()
    assert (feature_dir / "test_sequences.npy").is_file()
    assert (tmp_path / "scaler.joblib").is_file()
