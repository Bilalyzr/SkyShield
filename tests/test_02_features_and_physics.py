"""Layer 2 - features and physics: sliding-window kinematics, the train-only scaler and the rule engine.

Covers F2 (feature pipeline) and F4 (physics layer): windows that are finite
and complete, a scaler that never sees a row outside the training split, and
kinematic limits that clean flight never breaks and impossible motion always
does.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest
import joblib
from sklearn.impute import SimpleImputer
from scripts import generate_sample_data as generator
from ml_pipeline import config, features, geo, ingestion, physics, splits
from tests.helpers import small_settings, straight_track, turning_track


# ---------------------------------------------------------------------------
# Kinematics, windows and the train-only scaler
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
# The pipeline end to end
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Finite features: per-message kinematics and the windows fed to the detectors
# ---------------------------------------------------------------------------

TRANSITION_QUANTITIES = ["dt_s", "distance_m", "implied_accel_mps2", "turn_rate_dps", "vertical_rate_delta_mps"]


def test_per_message_kinematics_are_finite_once_they_are_defined():
    """The transition quantities the PRD names are finite on every message that has the history they need."""
    for frame in (straight_track(messages=80), turning_track(messages=80)):
        kinematics = features.add_kinematics(ingestion.ingest(frame).frame)
        assert kinematics[TRANSITION_QUANTITIES].iloc[0].isna().all()  # nothing to compare the first message with
        assert kinematics[TRANSITION_QUANTITIES].iloc[1].isna().sum() == 1  # acceleration needs two transitions
        assert np.isfinite(kinematics[TRANSITION_QUANTITIES].iloc[2:].to_numpy(dtype="float64")).all()


def test_window_features_of_regular_flights_contain_no_nan_or_inf():
    for frame in (straight_track(messages=80), turning_track(messages=80)):
        windows = features.build_windows(ingestion.ingest(frame).frame, features.WindowConfig())
        values = windows.tabular[list(features.WINDOW_FEATURES)].to_numpy(dtype="float64")
        assert values.shape[1] == len(features.WINDOW_FEATURES) > 0 and len(values) > 0
        assert np.isfinite(values).all()
        assert np.isfinite(windows.sequences[1:]).all()  # every window that holds the aircraft's full history
        undefined = np.argwhere(~np.isfinite(windows.sequences[0]))
        assert undefined.size and set(undefined[:, 0]) <= {0, 1}  # only its first two messages lack one


def test_scaled_window_features_and_sequences_are_finite_in_every_split(phase2):
    for name in [split.value for split in config.Split]:
        assert np.isfinite(phase2.scaled_tabular[name]).all(), name
        assert np.isfinite(phase2.scaled_sequences[name]).all(), name
