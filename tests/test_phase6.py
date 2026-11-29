"""Phase 6: real datasets, the harness on real data, the helper script and the container files.

The real datasets are not redistributed with SkyShield and none of them can be
fetched by a test, so the import contracts are exercised on stand-in files
that follow the published layouts exactly: OpenSky's Trino state-vector
columns, the Mendeley dataset's field table, and tracking-feature extracts in
the spellings a receiver export is likely to use. What these tests prove is
the import logic and its provenance bookkeeping; results on the real files
themselves remain a manual step (see README).
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_pipeline import config, datasets, gnss_module, ingestion
from scripts import generate_sample_data as generator
from scripts import run_experiments as rx
from scripts import run_all

SEED = 42
REPO = Path(__file__).resolve().parents[1]
REAL = config.DataSource.REAL_RECORDED.value
ATTACK = config.DataSource.SIMULATED_ATTACK.value


# ---------------------------------------------------------------------------
# Stand-in files with the published layouts
# ---------------------------------------------------------------------------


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


@pytest.fixture(scope="module")
def sample():
    generated = generator.generate(generator.GeneratorConfig(seed=SEED, flights_per_cell=1, days=3))
    return generated, ingestion.ingest(generated.adsb).frame


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory, sample) -> Path:
    """A data/raw with every stand-in in place."""
    generated, clean = sample
    root = tmp_path_factory.mktemp("raw")
    write_opensky(root, clean)
    write_mendeley(root, clean["icao24"].iloc[0], clean)
    write_gnss_battery(root, "texbat", generated.gnss)
    write_gnss_battery(root, "oakbat", generated.gnss)
    return root


def _track(identity: str, start: pd.Timestamp, count: int) -> pd.DataFrame:
    frame = pd.DataFrame({
        "icao24": identity, "timestamp": start + pd.to_timedelta(np.arange(count), unit="s"),
        "latitude": 40.0 + np.arange(count) * 1e-4, "longitude": -74.0, "altitude": 10_000.0, "velocity": 220.0,
        "heading": 90.0, "vertical_rate": 0.0,
    })
    return ingestion.ingest(frame).frame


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


def test_a_detector_trained_on_one_battery_scores_another(sample):
    first = gnss_module.simulate_spoofing(sample[0].gnss, gnss_module.SpoofingSettings(seed=SEED)).frame
    second = gnss_module.simulate_spoofing(sample[0].gnss, gnss_module.SpoofingSettings(seed=SEED + 1)).frame
    loso = gnss_module.train_spoofing_detector(first, seed=SEED, n_estimators=25)

    cross = loso.detector.evaluate(second)

    assert set(cross) >= {"roc_auc", "pr_auc", "recall", "false_alarm_rate", "precision", "f1", "threshold", "records"}
    assert cross["records"] == len(second) and cross["spoofed_records"] == int(second["is_spoofed"].sum())
    assert cross["threshold"] == loso.detector.threshold
    assert 0.0 <= cross["roc_auc"] <= 1.0 and 0.0 <= cross["false_alarm_rate"] <= 1.0
    with pytest.raises(ValueError, match="is_spoofed"):
        loso.detector.evaluate(second.drop(columns="is_spoofed"))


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
# The harness on real data
# ---------------------------------------------------------------------------


def test_dataset_choice_and_usability_are_enforced(tmp_path, sample):
    _, clean = sample
    empty = datasets.load(tmp_path)
    assert rx.dataset_kind(rx.RunSettings(), empty) == "bootstrap"
    with pytest.raises(ValueError, match="--dataset real"):
        rx.dataset_kind(rx.RunSettings(dataset="real"), empty)
    with pytest.raises(ValueError, match="unknown dataset choice"):
        rx.dataset_kind(rx.RunSettings(dataset="anything"), empty)

    write_opensky(tmp_path, clean[clean["icao24"] == clean["icao24"].iloc[0]].head(40))
    small = datasets.load(tmp_path)
    assert rx.dataset_kind(rx.RunSettings(dataset="auto"), small) == "real"
    with pytest.raises(ValueError) as failure:
        rx.check_usable(small, rx.RunSettings(dataset="real"))
    assert "the attack simulator needs 8 aircraft" in str(failure.value) and "--min-track-messages" in str(failure.value)


def test_label_map_arguments_are_parsed_and_validated():
    assert rx._parse_label_map(["3=drift", "9=excluded"]) == ((3, "drift"), (9, None))
    for bad in ("drift", "3", "a=drift", "3="):
        with pytest.raises(argparse.ArgumentTypeError):
            rx._parse_label_map([bad])
    mapping = rx.label_mapping(rx.RunSettings(label_map=((3, "drift"),)))
    assert mapping[3] is config.AttackType.DRIFT and mapping[1] is config.AttackType.DRIFT and mapping[2] is config.AttackType.GHOST
    assert rx.label_mapping(rx.RunSettings(label_map=((1, "excluded"),)))[1] is None
    with pytest.raises(ValueError, match="no SkyShield family"):
        rx.label_mapping(rx.RunSettings(label_map=((3, "jamming"),)))


def test_bootstrap_mode_ignores_real_adsb_files_but_keeps_real_gnss(raw_dir):
    real = datasets.load(raw_dir)

    assert rx.dataset_kind(rx.RunSettings(dataset="bootstrap", raw_dir=raw_dir), real) == "bootstrap"
    assert real.gnss and real.has_adsb
    assert rx.dataset_kind(rx.RunSettings(dataset="auto", raw_dir=raw_dir), real) == "real"


def test_the_harness_runs_on_imported_files_and_records_their_provenance(raw_dir, tmp_path):
    settings = rx.RunSettings(
        seeds=(SEED,), dataset="real", raw_dir=raw_dir, output_dir=tmp_path,
        ae_epochs=2, clf_epochs=6, loso_trees=40, latency_updates=8,
    )

    results = rx.run(settings)

    exported = json.loads((tmp_path / rx.METRICS_FILE).read_text(encoding="utf-8"))
    assert exported["dataset"]["adsb"] == "real" and results["dataset"]["adsb"] == "real"
    assert exported["settings"]["dataset"] == "real" and exported["settings"]["min_track_messages"] == 280
    imported = exported["dataset"]["import"]
    assert {item["source"] for item in imported["files"]} == set(datasets.SOURCES)
    assert all(len(item["sha256"]) == 64 for item in imported["files"])
    assert set(imported["adsb"]["injected_by_family"]) == {"drift", "ghost"}
    assert exported["dataset"]["label_map"] == {"1": "drift", "2": "ghost", "3": None}  # the mapping in force
    assert exported["dataset"]["e6_skipped"] == []
    provenance = exported["per_seed"][str(SEED)]["dataset"]["rows_by_provenance"]
    assert provenance[REAL] > 0 and provenance[ATTACK] > 0
    assert set(exported["experiments"]) == {f"E{index}" for index in range(1, 10)}
    for strategy in ("in_domain", "cross_region", "cross_time"):
        assert exported["experiments"]["E6"][strategy]["skipped"] is None, strategy
    assert 0 < exported["experiments"]["E8"]["per_update_latency_ms"]["mean"] < config.MAX_PER_UPDATE_LATENCY_S * 1000.0
    gnss = exported["per_seed"][str(SEED)]["gnss_loso"]
    assert gnss["source"] == REAL and set(gnss["loso"]) == {"texbat", "oakbat"}
    assert gnss["loso"]["texbat"]["total_folds"] > 0
    assert set(gnss["cross_battery"]) == {"oakbat_to_texbat", "texbat_to_oakbat"}
    assert gnss["cross_battery"]["texbat_to_oakbat"]["records"] == imported["gnss"]["oakbat"]["records"]
    assert "Recorded flights" in exported["notes"]["data"] and "cross_battery" in exported["notes"]["gnss"]


def test_e6_records_a_strategy_a_capture_cannot_support(tmp_path):
    """A one-day capture cannot hold out whole days: E6 says so instead of failing."""
    generated = generator.generate(generator.GeneratorConfig(seed=SEED, flights_per_cell=3, days=1))
    write_opensky(tmp_path, ingestion.ingest(generated.adsb).frame)
    real = datasets.load(tmp_path)
    stats = datasets.survey(real.adsb.clean, window_size=30, min_track_messages=280)
    assert stats["flight_dates"] == 1 and stats["regions"] >= 3 and stats["aircraft_long_enough"] == 15
    context = rx.build_context(SEED, rx.RunSettings(dataset="real", raw_dir=tmp_path), real)

    e6 = rx.run_e6(context)

    assert e6["in_domain"]["skipped"] is None and e6["cross_region"]["skipped"] is None  # several regions: evaluated
    assert e6["cross_time"]["skipped"] == (
        "holding out flight_date needs at least three of them, found 1; use the flight strategy for this dataset")
    assert e6["cross_time"].keys() == e6["cross_region"].keys()
    assert all(np.isnan(value) for key, value in e6["cross_time"].items() if key != "skipped")


# ---------------------------------------------------------------------------
# The helper script
# ---------------------------------------------------------------------------


class Recorder:
    """Stands in for subprocess.run and remembers every command and its environment."""

    def __init__(self, code: int = 0):
        self.commands: list[list[str]] = []
        self.environments: list[dict[str, str] | None] = []
        self.code = code

    def __call__(self, command, cwd=None, env=None, **_):
        self.commands.append(list(command))
        self.environments.append(env)
        return subprocess.CompletedProcess(command, self.code)


def test_bootstrap_runs_the_documented_pipeline_with_the_current_interpreter(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)

    assert run_all.main(["bootstrap"]) == 0

    assert [command[0] for command in recorder.commands] == [sys.executable] * len(run_all.BOOTSTRAP_STEPS)
    assert recorder.commands[0][1:] == ["-m", "scripts.generate_sample_data"]
    assert recorder.commands[1][1:5] == ["-m", "ml_pipeline.ingestion", "--input", run_all.SAMPLE]
    assert recorder.commands[2][2] == "ml_pipeline.splits" and recorder.commands[3][2] == "ml_pipeline.features"
    assert "InferenceService.prepare()" in recorder.commands[-1][-1]
    for _, command in run_all.BOOTSTRAP_STEPS:
        if command[0] == "-m":
            assert importlib.util.find_spec(command[1]), command[1]
    assert run_all.SAMPLE == f"data/raw/sample/{generator.ADSB_FILE}"


def test_a_failing_step_stops_the_pipeline_and_its_code_is_returned(monkeypatch):
    recorder = Recorder(code=3)
    monkeypatch.setattr(run_all.subprocess, "run", recorder)

    assert run_all.main(["bootstrap"]) == 3 and len(recorder.commands) == 1
    assert run_all.main(["all"]) == 3 and len(recorder.commands) == 2  # `all` starts again at the first step


def test_commands_hand_their_arguments_over(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)

    assert run_all.main(["experiments", "--seeds", "42", "--dataset", "real"]) == 0
    assert run_all.main(["test", "-k", "ingestion", "-q"]) == 0
    assert run_all.main(["serve", "--reload"]) == 0

    experiments, test, serve = recorder.commands
    assert experiments == [sys.executable, "-m", "scripts.run_experiments", "--seeds", "42", "--dataset", "real"]
    assert test == [sys.executable, "-m", "pytest", "-k", "ingestion", "-q"]
    assert serve[:4] == [sys.executable, "-m", "uvicorn", "backend.main:app"] and serve[-1] == "--reload"
    assert config.settings.host in serve and str(config.settings.port) in serve
    assert recorder.environments == [None, None, {**os.environ, "OMP_NUM_THREADS": "1"}]  # the server alone


def test_the_server_gets_one_inference_thread_unless_the_caller_sets_another(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    assert run_all.main(["serve"]) == 0

    # the rest of the caller's environment reaches the server untouched, with its own value kept
    assert recorder.environments == [{**os.environ, "OMP_NUM_THREADS": "4"}]
    assert recorder.commands[0][-1] == config.settings.log_level.lower()


def test_docker_commands_go_through_compose(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    monkeypatch.setattr(run_all.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(run_all, "inside_container", lambda: False)  # the host side of the contract

    assert run_all.main(["--docker", "bootstrap"]) == 0
    assert run_all.main(["--docker", "test", "-q"]) == 0
    assert run_all.main(["--docker", "serve", "-d"]) == 0
    assert run_all.main(["--docker", "down"]) == 0

    assert recorder.commands == [
        ["docker", "compose", "run", "--rm", "skyshield", "python", "scripts/run_all.py", "bootstrap"],
        ["docker", "compose", "run", "--rm", "skyshield", "python", "scripts/run_all.py", "test", "-p", "no:cacheprovider", "-q"],
        ["docker", "compose", "up", "--build", "-d"],
        ["docker", "compose", "down"],
    ]


def test_docker_is_required_and_docker_only_commands_stay_there(monkeypatch, capsys):
    monkeypatch.setattr(run_all, "inside_container", lambda: False)  # the host side of the contract
    monkeypatch.setattr(run_all.shutil, "which", lambda name: None)
    assert run_all.main(["--docker", "bootstrap"]) == 1
    assert "docker was not found" in capsys.readouterr().err

    with pytest.raises(SystemExit) as stopped:
        run_all.main(["down"])
    assert stopped.value.code == 2 and "only applies to the container" in capsys.readouterr().err

    monkeypatch.setattr(run_all.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(run_all, "inside_container", lambda: True)  # as inside the image
    with pytest.raises(SystemExit):
        run_all.main(["--docker", "test"])
    assert "already inside the container" in capsys.readouterr().err

    recorder = Recorder()  # inside the image the same command runs in place
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    assert run_all.main(["test", "-q"]) == 0
    assert recorder.commands == [[sys.executable, "-m", "pytest", "-q"]]


def test_running_as_a_program_gives_the_server_one_inference_thread():
    """``python -m backend.main`` sets the thread count before the detectors are imported."""
    program = (
        "import os, runpy, sys\n"
        "from unittest.mock import patch\n"
        "import uvicorn\n"
        "sys.argv = ['backend.main']\n"
        "with patch.object(uvicorn, 'run'):\n"
        "    runpy.run_module('backend.main', run_name='__main__')\n"
        "import torch\n"
        "print(os.environ.get('OMP_NUM_THREADS'), torch.get_num_threads())\n"
    )
    inherited = subprocess.run([sys.executable, "-c", program], cwd=REPO, capture_output=True, text=True)
    assert inherited.returncode == 0, inherited.stderr
    assert inherited.stdout.strip().split()[-2:] == ["1", "1"]  # the variable and the pool torch built from it

    given = subprocess.run([sys.executable, "-c", program], cwd=REPO, capture_output=True, text=True,
                           env={**os.environ, "OMP_NUM_THREADS": "3"})
    assert given.stdout.strip().split()[-2:] == ["3", "3"]  # a value set by the caller wins


# ---------------------------------------------------------------------------
# The container files
# ---------------------------------------------------------------------------


def test_the_compose_stack_publishes_one_port_and_keeps_state_on_mounts():
    yaml = pytest.importorskip("yaml")
    stack = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))

    assert set(stack["services"]) == {"skyshield"}
    service = stack["services"]["skyshield"]
    assert service["ports"] == ["${SKYSHIELD_BIND:-127.0.0.1}:${SKYSHIELD_PORT:-8000}:8000"]
    # short syntax "source:target": the data directory is a bind mount, the database a named volume
    mounts = {target: source for source, target in (mount.split(":", 1) for mount in service["volumes"])}
    assert mounts == {"/app/data": "./data", "/var/lib/skyshield": "skyshield-state"}
    assert service["environment"]["SKYSHIELD_DATABASE_URL"] == "sqlite:////var/lib/skyshield/skyshield.db"
    assert service["environment"]["SKYSHIELD_HOST"] == "0.0.0.0"
    assert service["read_only"] is True and service["security_opt"] == ["no-new-privileges:true"]
    assert service["healthcheck"]["test"][0] == "CMD" and "/api/v1/health" in service["healthcheck"]["test"][-1]
    assert "skyshield-state" in stack["volumes"]


def test_the_image_runs_unprivileged_without_build_tools_or_repository_secrets():
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
    instructions = [line.strip() for line in dockerfile.splitlines() if line.strip() and not line.startswith("#")]

    assert instructions[-2] == 'ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]'
    assert instructions[-1] == 'CMD ["python", "-m", "backend.main"]'
    assert "EXPOSE 8000" in instructions and "HEALTHCHECK" in dockerfile and "FROM " in dockerfile
    users = [line for line in instructions if line.startswith("USER ")]
    assert users == ["USER skyshield"]
    copies = [line for line in instructions if line.startswith("COPY")]
    assert all(" --from=build " in line or " requirements.txt " in line or " --chown=skyshield:skyshield " in line for line in copies)
    assert not any(line.endswith(" .") for line in copies)  # never the whole checkout

    # this suite ships in the image and reads the build files, so the image must carry them
    assert "COPY --chown=skyshield:skyshield Dockerfile docker-compose.yml .dockerignore ./" in copies
    ignored = [line.strip() for line in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()]
    for pattern in (".git", ".venv", ".env", "data", "*.pdf", "*.db", "*.joblib", "*.pt"):
        assert pattern in ignored, pattern
    assert "!.env.example" in ignored and "!data/.gitkeep" not in ignored
    assert not {"Dockerfile", "docker-compose.yml", ".dockerignore"} & set(ignored)


def test_compose_renders():
    if shutil.which("docker") is None:
        pytest.skip("docker is not installed")
    rendered = subprocess.run(["docker", "compose", "config", "--quiet"], cwd=REPO, capture_output=True, text=True)
    if rendered.returncode != 0 and "docker" in rendered.stderr.lower() and "connect" in rendered.stderr.lower():
        pytest.skip("the Docker engine is not running")
    assert rendered.returncode == 0, rendered.stderr


def healthcheck_codes():
    """The healthcheck's Python code as the Dockerfile and the compose file state it."""
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
    in_dockerfile = re.search(r'HEALTHCHECK .*?CMD \["python", "-c", "(.*?)"\]', dockerfile, re.S).group(1)
    yaml = pytest.importorskip("yaml")
    in_compose = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["skyshield"]["healthcheck"]["test"]
    assert in_compose[:3] == ["CMD", "python", "-c"]
    return {"Dockerfile": in_dockerfile, "docker-compose.yml": in_compose[3]}


@pytest.mark.parametrize("where", ["Dockerfile", "docker-compose.yml"])
def test_the_healthcheck_exits_zero_only_when_the_server_answers(where):
    code = healthcheck_codes()[where].replace("127.0.0.1:8000", "127.0.0.1:{port}")

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            # the API's answer to /api/v1/health; anything else is a 404, as the real server replies
            self.send_response(200 if self.path == "/api/v1/health" else 404)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Health)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        healthy = subprocess.run([sys.executable, "-c", code.format(port=port)], capture_output=True, text=True)
        assert healthy.returncode == 0, healthy.stderr  # a server that answers is healthy
    finally:
        server.shutdown()
        server.server_close()
    dead = subprocess.run([sys.executable, "-c", code.format(port=port)], capture_output=True, text=True)
    assert dead.returncode != 0  # nothing listening: not healthy
    # the same command against a server that answers 404 on the health path is not healthy either
    wrong = code.replace("/api/v1/health", "/definitely-missing")
    server = http.server.HTTPServer(("127.0.0.1", 0), Health)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        broken = subprocess.run([sys.executable, "-c", wrong.format(port=port)], capture_output=True, text=True)
        assert broken.returncode != 0
    finally:
        server.shutdown()
        server.server_close()


def test_the_entry_point_explains_what_the_container_cannot_do(tmp_path, monkeypatch):
    from scripts import docker_entrypoint

    data = tmp_path / "data"
    state = tmp_path / "state"
    data.mkdir()
    state.mkdir()
    monkeypatch.setenv("SKYSHIELD_DATA_DIR", str(data))
    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{state.as_posix()}/skyshield.db")
    assert docker_entrypoint._problems() == []  # serving models are missing, but data/ can take them

    (data / "models" / "serving").mkdir(parents=True)
    (data / "models" / "serving" / "manifest.json").write_text("{}", encoding="utf-8")
    missing = tmp_path / "missing"  # no volume was mounted here
    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{missing.as_posix()}/skyshield.db")
    problems = docker_entrypoint._problems()
    assert len(problems) == 1 and "not writable" in problems[0] and "skyshield-state" in problems[0]

    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{state.as_posix()}/skyshield.db")
    (data / "models" / "serving" / "manifest.json").unlink()
    monkeypatch.setenv("SKYSHIELD_DATA_DIR", str(tmp_path / "elsewhere"))  # a data/ the user cannot write
    problems = docker_entrypoint._problems()
    assert len(problems) == 1 and "holds no serving models and is not writable" in problems[0] and "bootstrap" in problems[0]


def test_the_entry_point_runs_the_given_command_or_refuses_to(tmp_path, monkeypatch, capsys):
    from scripts import docker_entrypoint

    data = tmp_path / "data"
    state = tmp_path / "state"
    (data / "models" / "serving").mkdir(parents=True)
    (data / "models" / "serving" / "manifest.json").write_text("{}", encoding="utf-8")
    state.mkdir()
    monkeypatch.setenv("SKYSHIELD_DATA_DIR", str(data))
    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{state.as_posix()}/skyshield.db")
    executed = {}
    monkeypatch.setattr(docker_entrypoint.os, "execvp", lambda name, argv: executed.update(name=name, argv=list(argv)))

    assert docker_entrypoint.main(["python", "scripts/run_all.py", "bootstrap"]) == 0
    assert executed == {"name": "python", "argv": ["python", "scripts/run_all.py", "bootstrap"]}
    assert docker_entrypoint.main([]) == 0  # the image's default: the server
    assert executed == {"name": "python", "argv": ["python", "-m", "backend.main"]}

    monkeypatch.setenv("SKYSHIELD_DATABASE_URL", f"sqlite:///{(tmp_path / 'missing').as_posix()}/skyshield.db")
    assert docker_entrypoint.main([]) == 1
    assert "not writable" in capsys.readouterr().err
