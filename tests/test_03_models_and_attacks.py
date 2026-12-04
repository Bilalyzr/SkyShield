"""Layer 3 - attack simulator, ML and deep detectors, and the GNSS module.

Covers F6 (attack simulator), F3 (ML and deep models) and F5 (GNSS and
cross-source). The session fixtures build one deterministic dataset (two
attacks per family, seed 7) and train every detector once; all assertion
thresholds are calibrated on these fixed numbers, so they are stable rather
than lenient by accident.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import joblib
from sklearn.metrics import f1_score, roc_auc_score
from ml_pipeline.models import BaseDetector, DETECTOR_REGISTRY, baselines, sequence_model
from ml_pipeline import attack_simulator, config, features, geo, gnss_module, physics


# ---------------------------------------------------------------------------
# Attack simulator: the four families
# ---------------------------------------------------------------------------


ATTACK_SEED = 7
ATTACKS_PER_FAMILY = 2
LOSO_TREES = 150
AE_EPOCHS = 5
CLASSIFIER_EPOCHS = 20
SEED = 7
SPLIT_NAMES = [split.value for split in config.Split]
ATTACK_ROWS_PER_FAMILY = 120 * ATTACKS_PER_FAMILY

def test_attack_type_column_is_part_of_the_contract():
    assert config.ATTACK_TYPE_COLUMN == "attack_type"


def test_simulation_is_deterministic_and_seed_sensitive(phase2):
    repeat = attack_simulator.simulate(phase2.clean_frame, phase2.settings)
    pd.testing.assert_frame_equal(repeat.frame, phase2.attacks.frame)
    assert repeat.manifest["attacks"] == phase2.attacks.manifest["attacks"]

    other = attack_simulator.simulate(
        phase2.clean_frame,
        attack_simulator.AttackSettings(seed=ATTACK_SEED + 1, attacks_per_family=ATTACKS_PER_FAMILY, min_track_messages=280),
    )
    assert len(other.frame) != len(phase2.attacks.frame) or not other.frame["latitude"].equals(phase2.attacks.frame["latitude"])


def test_simulator_refuses_a_dirty_frame(phase2):
    dirty = phase2.sample.adsb  # generator output: duplicated timestamps and corrupt rows
    with pytest.raises(ValueError, match="ingest it first"):
        attack_simulator.simulate(dirty, phase2.settings)


def test_every_attack_row_is_tagged_and_labeled(phase2):
    attacked = phase2.frame.loc[phase2.frame[config.LABEL_COLUMN] > 0]

    assert len(attacked) == len(phase2.attacks.attacks) * 120  # injected + rewritten rows
    assert set(attacked[config.DATA_SOURCE_COLUMN]) == {config.DataSource.SIMULATED_ATTACK.value}
    counts = attacked[attack_simulator.ATTACK_TYPE_COLUMN].value_counts().to_dict()
    assert counts == {family.value: ATTACK_ROWS_PER_FAMILY for family in config.AttackType}
    for family in config.AttackType:
        rows = attacked.loc[attacked[attack_simulator.ATTACK_TYPE_COLUMN] == family.value]
        assert (rows[config.LABEL_COLUMN] == int(config.TrackLabel[family.name])).all()

    clean = phase2.frame.loc[phase2.frame[config.LABEL_COLUMN] == 0]
    assert (clean[attack_simulator.ATTACK_TYPE_COLUMN] == "").all()
    assert set(clean[config.DATA_SOURCE_COLUMN]) <= {tag.value for tag in config.DataSource}


def test_attack_rows_have_complete_keys(phase2):
    """Injected and rewritten rows must never carry NaT timestamps or NaN positions."""
    attacked = phase2.frame.loc[phase2.frame[config.LABEL_COLUMN] > 0]
    assert attacked["timestamp"].notna().all()
    assert attacked["latitude"].notna().all() and attacked["longitude"].notna().all()
    assert not attacked.duplicated(["icao24", "timestamp"]).any()


def test_clean_rows_outside_attacks_are_untouched(phase2):
    involved = {attack.icao24 for attack in phase2.attacks.attacks} | {
        attack.victim for attack in phase2.attacks.attacks
    }
    untouched = sorted(set(phase2.clean_frame["icao24"]) - involved)
    assert untouched  # the fixture leaves enough aircraft alone

    for icao24 in untouched:
        expected = phase2.clean_frame.loc[phase2.clean_frame["icao24"] == icao24, ["icao24", "timestamp", "latitude", "longitude"]]
        received = phase2.frame.loc[phase2.frame["icao24"] == icao24, ["icao24", "timestamp", "latitude", "longitude"]]
        pd.testing.assert_frame_equal(received.reset_index(drop=True), expected.reset_index(drop=True))


def test_ghost_is_a_physically_consistent_shadow(phase2):
    ghosts = [attack for attack in phase2.attacks.attacks if attack.family is config.AttackType.GHOST]
    assert len(ghosts) == ATTACKS_PER_FAMILY
    kinematics = features.add_kinematics(phase2.frame)

    for attack in ghosts:
        assert attack.icao24 not in set(phase2.clean_frame["icao24"])  # a fresh identity
        rows = phase2.frame.loc[phase2.frame["icao24"] == attack.icao24]
        assert len(rows) == 120

        victim = phase2.clean_frame.loc[phase2.clean_frame["icao24"] == attack.victim]
        paired = rows.merge(victim, on="timestamp", suffixes=("", "_victim"), how="inner")
        assert len(paired) >= 100
        offset = geo.haversine_m(
            paired["latitude"], paired["longitude"], paired["latitude_victim"], paired["longitude_victim"]
        )
        drawn = attack.parameters["lateral_offset_m"]
        assert 0.5 * drawn <= float(np.median(offset)) <= 1.5 * drawn

        ghost_kin = kinematics.loc[kinematics["icao24"] == attack.icao24].iloc[1:]
        deviation = (ghost_kin["implied_speed_mps"] - ghost_kin["speed_mps"]).abs() / ghost_kin["speed_mps"]
        assert (deviation < 0.5).mean() > 0.9  # the ghost flies exactly like it reports


def test_drift_walks_the_position_slowly_away(phase2):
    drifts = [attack for attack in phase2.attacks.attacks if attack.family is config.AttackType.DRIFT]
    assert len(drifts) == ATTACKS_PER_FAMILY

    def attack_window(frame: pd.DataFrame, attack) -> pd.Series:
        return (
            (frame["icao24"] == attack.icao24)
            & (frame["timestamp"] >= attack.started_at)
            & (frame["timestamp"] <= attack.ended_at)
        )

    for attack in drifts:
        rows = phase2.frame.loc[attack_window(phase2.frame, attack)]
        original = phase2.clean_frame.loc[attack_window(phase2.clean_frame, attack)]
        assert len(rows) == attack.messages == len(original)
        assert rows["timestamp"].tolist() == original["timestamp"].tolist()  # same messages, displaced in place

        displacement = geo.haversine_m(
            rows["latitude"].to_numpy(), rows["longitude"].to_numpy(),
            original["latitude"].to_numpy(), original["longitude"].to_numpy(),
        )
        assert (np.diff(displacement) > 0).all()  # gradual
        end_km = float(displacement[-1]) / 1000.0
        assert phase2.settings.drift_km[0] * 0.7 <= end_km <= phase2.settings.drift_km[1] * 1.3
        assert end_km == pytest.approx(attack.parameters["end_drift_m"] / 1000.0, rel=0.01)


def test_replay_repeats_an_earlier_segment_later(phase2):
    replays = [attack for attack in phase2.attacks.attacks if attack.family is config.AttackType.REPLAY]
    assert len(replays) == ATTACKS_PER_FAMILY

    for attack in replays:
        rows = phase2.frame.loc[phase2.frame["icao24"] == attack.icao24]
        replayed = rows.loc[rows["timestamp"] >= attack.started_at].sort_values("timestamp")
        assert len(replayed) == 120

        segment = phase2.clean_frame.loc[
            (phase2.clean_frame["icao24"] == attack.victim)
            & (phase2.clean_frame["timestamp"] >= pd.Timestamp(attack.parameters["replayed_from"]))
            & (phase2.clean_frame["timestamp"] <= pd.Timestamp(attack.parameters["replayed_to"]))
        ].sort_values("timestamp")
        paired_ok = len(segment) == 120
        assert paired_ok
        assert replayed["timestamp"].min() > segment["timestamp"].max()  # strictly later in time

        residual = geo.haversine_m(
            replayed["latitude"].to_numpy(), replayed["longitude"].to_numpy(),
            segment["latitude"].to_numpy(), segment["longitude"].to_numpy(),
        )
        assert residual.max() < 1.0  # the same trajectory, verbatim, row for row


def test_spoofing_continues_under_a_donor_identity(phase2):
    spoofs = [attack for attack in phase2.attacks.attacks if attack.family is config.AttackType.ICAO_SPOOFING]
    assert len(spoofs) == ATTACKS_PER_FAMILY

    for attack in spoofs:
        assert attack.donor == attack.icao24 and attack.donor != attack.victim
        donor_real = phase2.clean_frame.loc[phase2.clean_frame["icao24"] == attack.donor]
        assert len(donor_real) > 0  # a valid, recorded identity

        rows = phase2.frame.loc[phase2.frame["icao24"] == attack.donor]
        spoofed = rows.loc[rows["timestamp"] >= attack.started_at].sort_values("timestamp")
        assert len(spoofed) == 120
        assert spoofed["timestamp"].min() > donor_real["timestamp"].max()  # after the donor's real end

        victim = phase2.clean_frame.loc[phase2.clean_frame["icao24"] == attack.victim].sort_values("timestamp").tail(120)
        offset = geo.haversine_m(
            spoofed["latitude"].to_numpy(), spoofed["longitude"].to_numpy(),
            victim["latitude"].to_numpy(), victim["longitude"].to_numpy(),
        )
        drawn = attack.parameters["lateral_offset_m"]
        assert 0.5 * drawn <= float(np.median(offset)) <= 1.5 * drawn


def test_attacks_survive_ingestion(phase2):
    report = phase2.result.report
    # the input was ingested already, so nothing may be dropped or deduplicated away
    assert report.dropped == {} and report.duplicate_rows == 0

    for attack in phase2.attacks.attacks:
        window = (phase2.frame["icao24"] == attack.icao24) \
            & (phase2.frame["timestamp"] >= attack.started_at) \
            & (phase2.frame["timestamp"] <= attack.ended_at)
        rows = phase2.frame.loc[window]
        assert len(rows) == attack.messages
        assert (rows[config.DATA_SOURCE_COLUMN] == config.DataSource.SIMULATED_ATTACK.value).all()


def test_windows_carry_attack_labels_in_every_split(phase2):
    for name in SPLIT_NAMES:
        labels = phase2.datasets[name].tabular["label"]
        assert int((labels > 0).sum()) >= 8, name
    train_labels = phase2.datasets["train"].tabular["label"]
    assert set(int(value) for value in np.unique(train_labels)) == {0, 1, 2, 3, 4}  # every family trainable
    for name in SPLIT_NAMES:
        assert set(phase2.datasets[name].tabular["label"]) <= set(config.TrackLabel)


def test_physics_flags_replay_tracks_and_at_least_one_drift(phase2):
    """Replay always breaks continuity; the strongest drifts eventually do too.

    A gradual drift with a convex profile can stay under every physics limit
    for its whole span - that blind spot is exactly what experiment E4 (RQ2)
    measures, so the engine is not required to catch every drift here.
    """
    replay_rules = [
        physics.assess_track(phase2.frame.loc[phase2.frame["icao24"] == attack.icao24]).rules_triggered
        for attack in phase2.attacks.attacks if attack.family is config.AttackType.REPLAY
    ]
    assert replay_rules and all(physics.Rule.POSITION_JUMP in rules for rules in replay_rules)

    drift_assessments = [
        physics.assess_track(phase2.frame.loc[phase2.frame["icao24"] == attack.icao24])
        for attack in phase2.attacks.attacks if attack.family is config.AttackType.DRIFT
    ]
    assert any(physics.Rule.POSITION_JUMP in a.rules_triggered for a in drift_assessments)


def test_ghost_track_breaks_no_rule(phase2):
    """A ghost is physically plausible: exactly the point of the ML detectors."""
    for attack in (a for a in phase2.attacks.attacks if a.family is config.AttackType.GHOST):
        track = phase2.frame.loc[phase2.frame["icao24"] == attack.icao24]
        assert physics.assess_track(track).violations == ()


# ---------------------------------------------------------------------------
# Tabular detectors
# ---------------------------------------------------------------------------


def heldout(phase2) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The combined validation and test windows: training never sees them."""
    tabular = pd.concat([phase2.datasets["val"].tabular, phase2.datasets["test"].tabular], ignore_index=True)
    tabular_features = np.concatenate([phase2.scaled_tabular["val"], phase2.scaled_tabular["test"]])
    sequences = np.concatenate([phase2.scaled_sequences["val"], phase2.scaled_sequences["test"]])
    return tabular, tabular_features, sequences


def test_binary_baselines_reach_smoke_level_and_print_e1(phase2):
    _, features_heldout, _ = heldout(phase2)
    targets = pd.concat([phase2.datasets["val"].tabular, phase2.datasets["test"].tabular], ignore_index=True)["label"]
    y = baselines.binary_targets(targets)

    for name in (baselines.RANDOM_FOREST, baselines.XGBOOST, baselines.LIGHTGBM):
        model = baselines.train_baseline(
            name, baselines.BINARY_TASK, phase2.scaled_tabular["train"],
            baselines.binary_targets(phase2.datasets["train"].tabular["label"]),
        )
        metrics = baselines.detection_metrics(y, model.probabilities(features_heldout)[:, 1])
        print(f"\nE1 binary [{name}]: " + ", ".join(
            f"{key}={metrics[key]:.3f}" for key in config.EXPERIMENTS["E1"].metrics))

        assert set(config.EXPERIMENTS["E1"].metrics) <= set(metrics)
        assert metrics["precision"] >= 0.8
        assert metrics["detection_rate"] >= 0.35
        assert metrics["false_alarm_rate"] <= 0.05
        assert metrics["roc_auc"] >= 0.9
        assert metrics["pr_auc"] >= 0.8
        assert 0.0 <= metrics["threshold"] <= 1.0


def test_multiclass_baselines_reach_smoke_level_and_print_e2(phase2):
    tabular, features_heldout, _ = heldout(phase2)
    y = tabular["label"].to_numpy()

    for name in (baselines.RANDOM_FOREST, baselines.XGBOOST, baselines.LIGHTGBM):
        model = baselines.train_baseline(
            name, baselines.MULTICLASS_TASK, phase2.scaled_tabular["train"],
            phase2.datasets["train"].tabular["label"].to_numpy(),
        )
        probability = model.probabilities(features_heldout)
        predicted = model.classes[np.argmax(probability, axis=1)]
        metrics = baselines.multiclass_metrics(y, predicted, probability, model.classes)
        print(f"\nE2 multiclass [{name}]: macro_f1={metrics['macro_f1']:.3f} weighted_f1={metrics['weighted_f1']:.3f} "
              f"accuracy={metrics['accuracy']:.3f} roc_auc={metrics['roc_auc']:.3f} pr_auc={metrics['pr_auc']:.3f}")
        print(f"   per-class recall: {metrics['per_class_recall']}")

        assert set(config.EXPERIMENTS["E2"].metrics) <= set(metrics)
        assert metrics["weighted_f1"] >= 0.8
        assert metrics["accuracy"] >= 0.85
        assert metrics["roc_auc"] >= 0.85
        assert metrics["macro_f1"] >= 0.25
        matrix = np.asarray(metrics["confusion_matrix"])
        assert matrix.shape == (5, 5)
        assert (matrix.sum(axis=1) == np.bincount(y, minlength=5)).all()  # rows sum to class support


def test_baselines_round_trip_through_joblib(phase2, tmp_path):
    model = baselines.train_baseline(
        baselines.RANDOM_FOREST, baselines.BINARY_TASK, phase2.scaled_tabular["train"],
        baselines.binary_targets(phase2.datasets["train"].tabular["label"]),
    )
    _, features_heldout, _ = heldout(phase2)

    path = tmp_path / "baseline.joblib"
    baselines.save_baseline(model, path)
    restored = baselines.load_baseline(path)
    # sklearn accumulates parallel tree predictions in completion order, so the
    # probabilities of one forest agree only to float precision across calls.
    np.testing.assert_allclose(
        restored.probabilities(features_heldout), model.probabilities(features_heldout), rtol=1e-10, atol=1e-12
    )

    joblib.dump({"not": "a baseline"}, tmp_path / "other.joblib")
    with pytest.raises(TypeError, match="BaselineModel"):
        baselines.load_baseline(tmp_path / "other.joblib")


# ---------------------------------------------------------------------------
# Sequence detectors
# ---------------------------------------------------------------------------


def test_autoencoder_learns_clean_motion_and_scores_attacks_higher(phase2, sequence_detectors):
    tabular, _, sequences = heldout(phase2)
    attacked = tabular["label"].to_numpy() > 0

    history = sequence_detectors.ae_history.as_list()
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    errors = sequence_model.autoencoder_errors(sequence_detectors.autoencoder, sequences)
    separation = roc_auc_score(attacked.astype("int64"), errors)
    print(f"\nLSTM autoencoder: clean mean error {errors[~attacked].mean():.4f}, "
          f"attacked mean {errors[attacked].mean():.4f}, ROC-AUC {separation:.3f}")

    assert errors[attacked].mean() > 2.0 * errors[~attacked].mean()
    assert separation >= 0.6


def test_autoencoder_threshold_honours_the_far_budget(phase2, sequence_detectors):
    val_labels = phase2.datasets["val"].tabular["label"].to_numpy()
    test_labels = phase2.datasets["test"].tabular["label"].to_numpy()
    val_clean = sequence_model.autoencoder_errors(
        sequence_detectors.autoencoder, phase2.scaled_sequences["val"][val_labels == 0]
    )
    test_clean = sequence_model.autoencoder_errors(
        sequence_detectors.autoencoder, phase2.scaled_sequences["test"][test_labels == 0]
    )
    test_attacked = sequence_model.autoencoder_errors(
        sequence_detectors.autoencoder, phase2.scaled_sequences["test"][test_labels > 0]
    )

    threshold = sequence_model.calibrate_threshold(val_clean, target_far=config.TARGET_FALSE_ALARM_RATE)
    far = float((test_clean >= threshold).mean())
    detection = float((test_attacked >= threshold).mean())
    print(f"\nAE threshold {threshold:.4f} from clean val: FAR on clean test {far:.4f}, detection rate {detection:.3f}")

    assert far <= 0.05
    assert detection >= 0.03


def test_sequence_classifier_trains_and_round_trips(phase2, sequence_detectors, tmp_path):
    tabular, _, sequences = heldout(phase2)
    history = sequence_detectors.clf_history.as_list()
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    probabilities = sequence_model.classifier_probabilities(sequence_detectors.classifier, sequences)
    assert probabilities.shape == (len(tabular), 5)
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    predicted = np.argmax(probabilities, axis=1)
    macro = float(f1_score(tabular["label"], predicted, average="macro", zero_division=0))
    weighted = float(f1_score(tabular["label"], predicted, average="weighted", zero_division=0))
    print(f"\nLSTM classifier: macro F1 {macro:.3f}, weighted F1 {weighted:.3f}")
    assert macro >= 0.12
    assert weighted >= 0.45

    path = tmp_path / "classifier.pt"
    sequence_model.save_checkpoint(
        path, sequence_detectors.classifier, sequence_model.clean_for_checkpoint({"epochs": CLASSIFIER_EPOCHS, "seed": SEED})
    )
    restored, meta = sequence_model.load_checkpoint(path)
    assert meta["epochs"] == CLASSIFIER_EPOCHS
    np.testing.assert_allclose(
        sequence_model.classifier_probabilities(restored, sequences), probabilities, rtol=1e-5, atol=1e-6
    )


def test_autoencoder_checkpoint_round_trip(phase2, sequence_detectors, tmp_path):
    _, _, sequences = heldout(phase2)
    errors = sequence_model.autoencoder_errors(sequence_detectors.autoencoder, sequences)

    path = tmp_path / "autoencoder.pt"
    meta = sequence_model.clean_for_checkpoint({"far_target": config.TARGET_FALSE_ALARM_RATE, "threshold": 4.0})
    sequence_model.save_checkpoint(path, sequence_detectors.autoencoder, meta)

    restored, stored = sequence_model.load_checkpoint(path)
    assert stored == meta
    np.testing.assert_allclose(sequence_model.autoencoder_errors(restored, sequences), errors, rtol=1e-5)

    bad = tmp_path / "bad.pt"
    torch.save({"format": "something-else"}, bad)
    with pytest.raises(TypeError, match="checkpoint"):
        sequence_model.load_checkpoint(bad)


# ---------------------------------------------------------------------------
# GNSS spoofing and cross-source consistency
# ---------------------------------------------------------------------------


def test_gnss_spoofing_simulation_is_deterministic_and_tagged(phase2):
    repeat = gnss_module.simulate_spoofing(phase2.sample.gnss)
    pd.testing.assert_frame_equal(repeat.frame, phase2.gnss.frame)

    frame = phase2.gnss.frame
    spoofed = frame.loc[frame[gnss_module.IS_SPOOFED_COLUMN]]
    assert frame[gnss_module.IS_SPOOFED_COLUMN].dtype == bool
    assert 0 < len(spoofed) < len(frame)
    assert set(spoofed[config.DATA_SOURCE_COLUMN]) == {config.DataSource.SIMULATED_ATTACK.value}
    assert set(spoofed[config.ATTACK_TYPE_COLUMN]) == {gnss_module.GNSS_SPOOFING}
    assert (frame.loc[~frame[gnss_module.IS_SPOOFED_COLUMN], config.ATTACK_TYPE_COLUMN] == "").all()

    for scenario in phase2.gnss.scenarios:
        rows = frame.loc[frame["icao24"] == scenario.icao24].sort_values("timestamp")
        flags = rows[gnss_module.IS_SPOOFED_COLUMN].to_numpy()
        assert int(np.diff(flags.astype("int8")).clip(0).sum()) == 1  # exactly one contiguous span
        assert flags[: len(rows) // 3].sum() == 0  # confined to the second half of the track


def test_loso_metrics_are_honest_and_printed(phase2):
    aggregate = phase2.loso.aggregate
    print(f"\nGNSS LOSO ({aggregate['evaluable_folds']}/{aggregate['total_folds']} evaluable folds): "
          f"ROC {aggregate['mean_roc_auc']:.3f}, PR {aggregate['mean_pr_auc']:.3f}, recall {aggregate['mean_recall']:.3f}, "
          f"FAR {aggregate['mean_false_alarm_rate']:.4f}, F1 {aggregate['mean_f1']:.3f}")

    assert aggregate["evaluable_folds"] == len(phase2.gnss.scenarios)
    assert aggregate["mean_roc_auc"] >= 0.95
    assert aggregate["mean_recall"] >= 0.9
    assert aggregate["mean_false_alarm_rate"] <= 0.15
    assert aggregate["mean_f1"] >= 0.8


def test_gnss_detector_serves_and_round_trips(phase2, tmp_path):
    detector = phase2.loso.detector
    frame = phase2.gnss.frame
    clean = ~frame[gnss_module.IS_SPOOFED_COLUMN].astype(bool).to_numpy()
    spoofed = ~clean

    scores = detector.scores(frame)
    predictions = detector.predict(frame)
    assert predictions.shape == (len(frame),)
    serving_far = float(predictions[clean].mean())
    serving_recall = float(predictions[spoofed].mean())
    print(f"\nGNSS detector: FAR {serving_far:.4f} on clean, recall {serving_recall:.4f} on spoofed "
          f"(threshold {detector.threshold:.4f})")
    assert serving_far <= 0.03
    assert serving_recall >= 0.99

    path = tmp_path / "gnss_detector.joblib"
    detector.save(path)
    restored = gnss_module.GnssSpoofingDetector.load(path)
    np.testing.assert_array_equal(restored.scores(frame), scores)
    assert restored.meta["protocol"] == "leave-one-scenario-out"

    joblib.dump({"not": "a detector"}, tmp_path / "other.joblib")
    with pytest.raises(TypeError, match="GnssSpoofingDetector"):
        gnss_module.GnssSpoofingDetector.load(tmp_path / "other.joblib")


def test_cross_source_consistency_separates_clean_from_attacked(phase2):
    consistency = phase2.consistency
    gnss_spoofed = consistency.loc[consistency[gnss_module.IS_SPOOFED_COLUMN].astype(bool), "residual_h_m"]

    drift_keys = set(
        map(
            tuple,
            phase2.frame.loc[
                phase2.frame[attack_simulator.ATTACK_TYPE_COLUMN] == config.AttackType.DRIFT.value,
                ["icao24", "timestamp"],
            ].to_numpy(),
        )
    )
    keys = list(map(tuple, consistency[["icao24", "timestamp"]].to_numpy()))
    is_drift = np.asarray([key in drift_keys for key in keys])
    benign = ~is_drift & ~consistency[gnss_module.IS_SPOOFED_COLUMN].astype(bool).to_numpy()

    clean_residual = consistency.loc[benign, "residual_h_m"]
    drift_residual = consistency.loc[is_drift, "residual_h_m"]
    print(f"\nCross-source: {len(consistency):,} matched messages | benign residual median {clean_residual.median():.1f} m "
          f"| GNSS-spoofed median {gnss_spoofed.median():.1f} m | drift median {drift_residual.median():.1f} m")

    assert is_drift.sum() >= 100  # drift victims keep their GNSS pairing
    assert clean_residual.median() < 100.0
    assert (clean_residual <= 1000.0).mean() >= 0.95
    assert len(gnss_spoofed) > 0 and gnss_spoofed.median() > 1000.0
    assert drift_residual.median() > 1000.0


def test_persisted_models_reload_and_serve(phase2, tmp_path):
    """One flow: train, save, reload, verify the serving path."""
    baseline_path = tmp_path / "rf_binary.joblib"
    baselines.save_baseline(
        baselines.train_baseline(
            baselines.RANDOM_FOREST, baselines.BINARY_TASK, phase2.scaled_tabular["train"],
            baselines.binary_targets(phase2.datasets["train"].tabular["label"]),
        ),
        baseline_path,
    )
    train_labels = phase2.datasets["train"].tabular["label"].to_numpy()
    autoencoder, _ = sequence_model.train_autoencoder(
        phase2.scaled_sequences["train"][train_labels == 0], epochs=1, seed=SEED
    )
    checkpoint_path = tmp_path / "ae.pt"
    sequence_model.save_checkpoint(checkpoint_path, autoencoder, {"stage": "smoke"})
    gnss_path = tmp_path / "gnss.joblib"
    phase2.loso.detector.save(gnss_path)

    assert baselines.load_baseline(baseline_path).task == baselines.BINARY_TASK
    reloaded_ae, meta = sequence_model.load_checkpoint(checkpoint_path)
    assert meta["stage"] == "smoke"
    assert reloaded_ae.cfg.channels == len(features.SEQUENCE_CHANNELS)
    detector = gnss_module.GnssSpoofingDetector.load(gnss_path)
    assert detector.meta["scenarios"] == phase2.loso.aggregate["total_folds"]

# ---------------------------------------------------------------------------
# Recorded batteries: a detector trained on one scores another
# ---------------------------------------------------------------------------


def test_a_detector_trained_on_one_battery_scores_another(sample):
    first = gnss_module.simulate_spoofing(sample[0].gnss, gnss_module.SpoofingSettings(seed=config.DEFAULT_SEED)).frame
    second = gnss_module.simulate_spoofing(sample[0].gnss, gnss_module.SpoofingSettings(seed=config.DEFAULT_SEED + 1)).frame
    loso = gnss_module.train_spoofing_detector(first, seed=config.DEFAULT_SEED, n_estimators=25)

    cross = loso.detector.evaluate(second)

    assert set(cross) >= {"roc_auc", "pr_auc", "recall", "false_alarm_rate", "precision", "f1", "threshold", "records"}
    assert cross["records"] == len(second) and cross["spoofed_records"] == int(second["is_spoofed"].sum())
    assert cross["threshold"] == loso.detector.threshold
    assert 0.0 <= cross["roc_auc"] <= 1.0 and 0.0 <= cross["false_alarm_rate"] <= 1.0
    with pytest.raises(ValueError, match="is_spoofed"):
        loso.detector.evaluate(second.drop(columns="is_spoofed"))




# ---------------------------------------------------------------------------
# Every detector scores within its valid range
# ---------------------------------------------------------------------------


def test_every_detector_scores_within_its_valid_range(phase2, sequence_detectors):
    windows = len(phase2.datasets["test"].tabular)
    binary = baselines.binary_targets(phase2.datasets["train"].tabular["label"])
    for kind in (baselines.RANDOM_FOREST, baselines.XGBOOST, baselines.LIGHTGBM):
        model = baselines.train_baseline(kind, baselines.BINARY_TASK, phase2.scaled_tabular["train"], binary, seed=SEED)
        assert isinstance(model, BaseDetector)
        assert model.predict_proba(phase2.scaled_tabular["test"]).shape == (windows,)
        probability = model.probabilities(phase2.scaled_tabular["test"])
        assert probability.shape == (windows, 2)
        assert np.isfinite(probability).all() and (probability >= 0.0).all() and (probability <= 1.0).all()
        assert np.allclose(probability.sum(axis=1), 1.0)

    families = sequence_model.classifier_probabilities(sequence_detectors.classifier, phase2.scaled_sequences["test"])
    assert families.shape == (windows, len(config.TrackLabel))
    assert np.isfinite(families).all() and (families >= 0.0).all() and (families <= 1.0).all()
    assert np.allclose(families.sum(axis=1), 1.0)

    errors = sequence_model.autoencoder_errors(sequence_detectors.autoencoder, phase2.scaled_sequences["test"])
    assert errors.shape == (windows,)
    assert np.isfinite(errors).all() and (errors >= 0.0).all()  # reconstruction errors: never negative


def test_transformer_autoencoder_and_detector_registry(phase2, tmp_path):
    train_labels = phase2.datasets["train"].tabular["label"].to_numpy()
    clean_train = phase2.scaled_sequences["train"][train_labels == 0]
    transformer_ae, history = sequence_model.train_autoencoder(
        clean_train,
        architecture=sequence_model.AUTOENCODER_TRANSFORMER,
        epochs=2,
        seed=SEED,
    )
    assert isinstance(transformer_ae, sequence_model.TransformerAutoencoder)
    assert history.kind == sequence_model.AUTOENCODER_TRANSFORMER
    errors = sequence_model.autoencoder_errors(transformer_ae, phase2.scaled_sequences["test"])
    assert errors.shape == (len(phase2.scaled_sequences["test"]),)
    assert np.isfinite(errors).all() and (errors >= 0.0).all()

    ckpt = tmp_path / "transformer_ae.pt"
    sequence_model.save_checkpoint(ckpt, transformer_ae, {"arch": sequence_model.AUTOENCODER_TRANSFORMER})
    reloaded, meta = sequence_model.load_checkpoint(ckpt)
    assert isinstance(reloaded, sequence_model.TransformerAutoencoder)
    assert meta["arch"] == sequence_model.AUTOENCODER_TRANSFORMER
    np.testing.assert_allclose(sequence_model.autoencoder_errors(reloaded, phase2.scaled_sequences["test"]), errors, rtol=1e-5)

    assert {
        baselines.RANDOM_FOREST,
        baselines.XGBOOST,
        baselines.LIGHTGBM,
        sequence_model.AUTOENCODER,
        sequence_model.AUTOENCODER_TRANSFORMER,
        sequence_model.CLASSIFIER,
    } <= set(DETECTOR_REGISTRY)
    seq_detector = sequence_model.SequenceDetector(sequence_model.AUTOENCODER_TRANSFORMER, epochs=1, seed=SEED)
    seq_detector.train(phase2.scaled_sequences["train"], train_labels)
    assert isinstance(seq_detector, BaseDetector)
    scores = seq_detector.predict_proba(phase2.scaled_sequences["test"])
    assert scores.shape == (len(phase2.scaled_sequences["test"]),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
