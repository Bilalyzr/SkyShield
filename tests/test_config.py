"""Tests for the cross-cutting contract in `ml_pipeline/config.py`."""

import os
import random

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from ml_pipeline import config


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
