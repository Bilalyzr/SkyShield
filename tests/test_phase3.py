"""Phase 3: adversarial lab, fusion, explainability and the E1-E9 harness.

The module fixture builds one small dataset (sample seed 7, two attacks per
family) and quick detectors; every test runs against it. The end-to-end test
runs the real harness with reduced training budgets and verifies the exported
artifact covers every metric the PRD requires.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_pipeline import adversarial_lab, config, explainability, features, fusion as fusion_module, physics
from ml_pipeline.models import baselines, sequence_model
from scripts import run_experiments as rx

SEED = 7
FAMILY_LABELS = {family.value: int(config.TrackLabel[family.name]) for family in config.AttackType}


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def phase3(tmp_path_factory):
    context = rx.build_context(SEED, rx.RunSettings(flights_per_cell=1, days=3, attacks_per_family=2))

    train_features = pd.DataFrame(context.scaled["train"], columns=list(features.WINDOW_FEATURES))
    xgb = baselines.train_baseline(
        baselines.XGBOOST, baselines.BINARY_TASK, train_features, context.binary["train"], seed=SEED
    )
    clf, _ = sequence_model.train_classifier(
        context.sequences["train"], context.labels["train"], epochs=4, learning_rate=2e-3, seed=SEED
    )

    probability = {name: xgb.probabilities(context.scaled[name])[:, 1] for name in ("train", "val", "test")}
    physics_risk = {
        name: physics.assess_windows(dataset.tabular)["physics_risk"].to_numpy()
        for name, dataset in context.datasets.items()
    }
    cross = {
        name: fusion_module.cross_source_window_scores(dataset.tabular, context.consistency, context.window.window_size)
        for name, dataset in context.datasets.items()
    }
    components = {
        name: fusion_module.make_components(probability[name], physics_risk[name], cross[name])
        for name in ("train", "val", "test")
    }
    fusion = fusion_module.FusionModel.fit(
        components["train"], context.binary["train"], components["val"], context.binary["val"],
        method=fusion_module.ISOTONIC, target_far=config.TARGET_FALSE_ALARM_RATE,
    )

    attacked_test = np.flatnonzero(context.binary["test"] == 1)
    return {
        "context": context,
        "xgb": xgb,
        "clf": clf,
        "components": components,
        "fusion": fusion,
        "attacked_test": attacked_test,
        "attacked_sequences": context.sequences["test"][context.binary["test"] == 1],
    }


# ---------------------------------------------------------------------------
# Adversarial lab: evasion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("epsilon", adversarial_lab.ATTACK_BUDGETS)
def test_fgsm_and_pgd_stay_inside_the_budget_and_bounds(phase3, epsilon):
    context, clf = phase3["context"], phase3["clf"]
    attacked = phase3["attacked_sequences"]
    plausible = context.bounds.clip_array(attacked)  # attacks launch from inside the plausible range

    for name, attack in (("fgsm", adversarial_lab.fgsm), ("pgd", adversarial_lab.pgd)):
        adversarial = attack(clf, attacked, epsilon, context.bounds)
        assert adversarial.shape == attacked.shape and np.isfinite(adversarial).all()
        assert context.bounds.contains(adversarial).all()
        assert (adversarial_lab.linf_distance(plausible, adversarial) <= epsilon + 1e-6).all()


def test_pgd_drives_windows_toward_the_clean_class(phase3):
    clf, bounds = phase3["clf"], phase3["context"].bounds
    attacked = phase3["attacked_sequences"]
    before = sequence_model.classifier_probabilities(clf, attacked)[:, 0].mean()
    after = sequence_model.classifier_probabilities(clf, adversarial_lab.pgd(clf, attacked, 0.3, bounds))[:, 0].mean()
    assert after >= before  # the attack pushes probability mass onto the clean class
    assert not np.allclose(after, before)


def test_temporal_attacks_are_deterministic_and_structural(phase3):
    attacked = phase3["attacked_sequences"]

    shifted = adversarial_lab.temporal_shift(attacked, shift=5)
    assert np.array_equal(shifted, adversarial_lab.temporal_shift(attacked, shift=5))
    assert not np.array_equal(shifted, attacked)
    assert np.allclose(shifted[:, 5:], attacked[:, :-5], atol=1e-6)  # a circular shift

    warped = adversarial_lab.time_warp(attacked, factor=1.25)
    assert np.allclose(warped[:, 0], attacked[:, 0], atol=1e-5)  # the first message anchors the warp
    assert not np.array_equal(warped, attacked)
    with pytest.raises(ValueError):
        adversarial_lab.time_warp(attacked, factor=1.0)


def test_invalid_attack_arguments_are_rejected(phase3):
    clf, bounds = phase3["clf"], phase3["context"].bounds
    attacked = phase3["attacked_sequences"]
    with pytest.raises(ValueError):
        adversarial_lab.fgsm(clf, attacked, 0.0, bounds)
    with pytest.raises(ValueError):
        adversarial_lab.pgd(clf, attacked, 0.1, bounds, steps=0)


# ---------------------------------------------------------------------------
# Adversarial lab: poisoning and sanitization
# ---------------------------------------------------------------------------


def test_poison_labels_flips_exactly_the_requested_share(phase3):
    labels = phase3["context"].labels["train"]
    attacked = int((labels > 0).sum())

    clean_labels, clean_report = adversarial_lab.poison_labels(labels, 0.0, SEED)
    assert clean_report.flipped == 0 and np.array_equal(clean_labels, labels)

    poisoned, report = adversarial_lab.poison_labels(labels, 0.01, SEED)
    expected = min(int(round(0.01 * len(labels))), attacked)
    assert report.flipped == expected
    assert report.actual_rate == pytest.approx(expected / len(labels))
    changed = np.flatnonzero(poisoned != labels)
    assert len(changed) == expected and (labels[changed] > 0).all() and (poisoned[changed] == 0).all()

    capped, cap_report = adversarial_lab.poison_labels(labels, 0.5, SEED)
    assert cap_report.flipped == attacked  # cannot flip more attacked windows than exist
    assert cap_report.actual_rate == pytest.approx(attacked / len(labels))

    repeat, _ = adversarial_lab.poison_labels(labels, 0.01, SEED)
    assert np.array_equal(poisoned, repeat)  # deterministic for a seed

    with pytest.raises(ValueError):
        adversarial_lab.poison_labels(labels, 1.5, SEED)


def test_sanitization_removes_mislabeled_rows_and_keeps_clean_ones(phase3):
    context = phase3["context"]
    tabular = context.datasets["train"].tabular
    labels = context.labels["train"]
    poisoned, report = adversarial_lab.poison_labels(labels, 0.02, SEED)
    mislabelled = np.flatnonzero((labels > 0) & (poisoned == 0))

    keep, sanitization = adversarial_lab.sanitize_training(tabular, poisoned)

    caught = 1.0 - keep[mislabelled].mean()          # share of mislabelled rows removed
    kept_clean = keep[poisoned == 0].mean()          # share of genuine clean rows kept
    assert caught >= 0.4, sanitization               # ghosts are physically consistent and partly survive by design
    assert kept_clean >= 0.95, sanitization
    assert sanitization["removed"] == int((~keep).sum())
    assert 0.0 <= sanitization["removed_clean_share"] <= 1.0


def test_adversarial_training_hardens_against_pgd(phase3):
    context = phase3["context"]
    labels = context.labels["train"]
    attacked_test = phase3["attacked_sequences"]
    epsilon = 0.1

    standard, _ = sequence_model.train_classifier(
        context.sequences["train"], labels, epochs=3, learning_rate=2e-3, seed=SEED
    )
    hardened, history, wall_time = adversarial_lab.adversarial_training(
        context.sequences["train"], labels, epsilon, context.bounds, epochs=3, learning_rate=2e-3, seed=SEED
    )

    def robust_accuracy(model) -> float:
        adversarial = adversarial_lab.pgd(model, attacked_test, epsilon, context.bounds)
        return float((np.argmax(sequence_model.classifier_probabilities(model, adversarial), axis=1) > 0).mean())

    assert robust_accuracy(hardened) >= robust_accuracy(standard)
    assert wall_time > 0
    assert len(history) == 3 and all(np.isfinite(entry["train_loss"]) for entry in history)
    assert all(entry["adversarial_rows"] == int((labels > 0).sum()) for entry in history)

    with pytest.raises(ValueError, match="attacked windows"):
        adversarial_lab.adversarial_training(
            context.sequences["train"], np.zeros_like(labels), epsilon, context.bounds, epochs=1
        )


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def test_fusion_risk_confidence_and_threshold(phase3):
    fusion, components = phase3["fusion"], phase3["components"]
    context = phase3["context"]

    risk = fusion.risk(components["test"])
    confidence = fusion.confidence(components["test"])
    assert (risk >= 0).all() and (risk <= 100).all()
    assert (confidence >= 0).all() and (confidence <= 1).all()

    clean_calibration = components["val"][context.binary["val"] == 0]
    empirical_far = float(fusion.predict(clean_calibration).mean())
    allowance = 1.0 / len(clean_calibration)  # the empirical threshold admits at most k clean scores
    assert empirical_far <= config.TARGET_FALSE_ALARM_RATE + allowance + 1e-9

    weights = fusion.weights()
    assert set(weights) == set(fusion_module.COMPONENT_NAMES)
    assert all(weight > 0 for weight in weights.values())  # every stream is positive evidence


def test_fusion_calibrators_and_persistence(phase3, tmp_path):
    context, components = phase3["context"], phase3["components"]

    variants = {}
    for method in (fusion_module.PLATT, fusion_module.ISOTONIC, fusion_module.NONE):
        variants[method] = fusion_module.FusionModel.fit(
            components["train"], context.binary["train"], components["val"], context.binary["val"], method=method
        )
        probabilities = variants[method].probabilities(components["test"])
        assert ((probabilities >= 0) & (probabilities <= 1)).all()

    with pytest.raises(ValueError, match="unknown calibration method"):
        fusion_module.FusionModel.fit(
            components["train"], context.binary["train"], components["val"], context.binary["val"], method="magic"
        )
    single_class = context.binary["val"].copy()
    with pytest.raises(ValueError, match="calibration"):
        fusion_module.FusionModel.fit(components["train"], context.binary["train"], components["val"], single_class * 0)

    isotonic = phase3["fusion"]
    path = tmp_path / "fusion.joblib"
    isotonic.save(path)
    restored = fusion_module.FusionModel.load(path)
    np.testing.assert_allclose(
        restored.probabilities(components["test"]), isotonic.probabilities(components["test"]), rtol=1e-9
    )
    import joblib

    joblib.dump({"not": "fusion"}, tmp_path / "other.joblib")
    with pytest.raises(TypeError, match="FusionModel"):
        fusion_module.FusionModel.load(tmp_path / "other.joblib")


def test_cross_source_scores_cover_the_paired_windows(phase3):
    context = phase3["context"]
    scores = fusion_module.cross_source_window_scores(
        context.datasets["test"].tabular, context.consistency, context.window.window_size
    )
    assert len(scores) == len(context.datasets["test"])
    assert ((scores >= 0) & (scores <= 1)).all()
    # windows of injected ADS-B aircraft (ghost, spoofed donor) have no GNSS
    # record by construction, so their score is legitimately zero
    assert (scores > 0).mean() > 0.6


def test_threshold_at_far_admits_at_most_k_clean_scores():
    scores = np.concatenate([np.zeros(200), [0.8, 0.9, 1.0]])
    threshold = fusion_module.threshold_at_far(scores, target_far=0.01)
    assert 0.9 < threshold < 0.91            # just above the second-largest: floor(0.01 * 203) = 2
    assert (scores >= threshold).sum() == 1  # only the maximum clears it
    tied = np.concatenate([np.zeros(200), np.full(10, 0.5)])  # an isotonic-style tie group
    tied_threshold = fusion_module.threshold_at_far(tied, target_far=0.01)
    assert (tied >= tied_threshold).sum() == 0  # a tie group is never admitted wholesale
    with pytest.raises(ValueError):
        fusion_module.threshold_at_far(scores, target_far=0.0)


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------


def test_every_feature_has_a_human_readable_name():
    for name in (*features.WINDOW_FEATURES, *features.SEQUENCE_CHANNELS):
        rendered = explainability.human_name(name)
        assert rendered and rendered != name
        assert "_" not in rendered or " " in rendered
    assert "implied" in explainability.human_name("implied_speed_mps_max")


def test_tabular_explanations_are_ranked_and_readable(phase3):
    context, xgb = phase3["context"], phase3["xgb"]
    rows = context.datasets["test"].tabular.iloc[phase3["attacked_test"]]

    explanations = explainability.explain_tabular(xgb, rows, top_k=5)

    assert len(explanations) == len(rows)
    for drivers in explanations:
        assert len(drivers) == 5
        magnitudes = [abs(driver["value"]) for driver in drivers]
        assert magnitudes == sorted(magnitudes, reverse=True)
        assert all(driver["description"] for driver in drivers)
        assert [driver["rank"] for driver in drivers] == [1, 2, 3, 4, 5]


def test_sequence_and_fusion_attributions(phase3):
    clf, fusion, components = phase3["clf"], phase3["fusion"], phase3["components"]

    attributions = explainability.sequence_attribution(clf, phase3["attacked_sequences"], top_k=5)
    assert len(attributions) == len(phase3["attacked_sequences"])
    assert {driver["feature"] for drivers in attributions for driver in drivers} <= set(features.SEQUENCE_CHANNELS)
    importance = explainability.fusion_component_importance(fusion, components["test"])
    assert {entry["component"] for entry in importance} <= set(fusion_module.COMPONENT_NAMES)
    assert all(np.isfinite(entry["mean_risk_drop"]) for entry in importance)


def test_explain_alert_assembles_one_alert(phase3):
    context = phase3["context"]
    row = context.datasets["test"].tabular.iloc[[phase3["attacked_test"][0]]]
    sequence = phase3["attacked_sequences"][:1]

    alert = explainability.explain_alert(
        tabular_model=phase3["xgb"], row=row,
        sequence_model_trained=phase3["clf"], sequence=sequence,
        fusion_model=phase3["fusion"], components=phase3["components"]["test"].iloc[[phase3["attacked_test"][0]]],
    )

    assert alert["banner"] == config.SAFETY_BANNER
    assert alert["icao24"] == row["icao24"].iloc[0]
    assert len(alert["tabular"]) == 5 and len(alert["sequence"]) == 5
    assert alert["fusion_components"]
    with pytest.raises(ValueError):
        explainability.explain_alert(
            tabular_model=phase3["xgb"], row=row,
            sequence_model_trained=phase3["clf"], sequence=phase3["attacked_sequences"][:2],
        )


def test_attack_mechanic_agreement_is_bounded(phase3):
    context, xgb = phase3["context"], phase3["xgb"]
    rows = context.datasets["test"].tabular.iloc[phase3["attacked_test"]]
    explanations = explainability.explain_tabular(xgb, rows, top_k=5)
    families = [
        config.AttackType[config.TrackLabel(int(value)).name] for value in context.labels["test"][phase3["attacked_test"]]
    ]

    agreement = explainability.attack_mechanic_agreement(explanations, families)

    assert 0.0 <= agreement["shap_attack_mechanic_agreement"] <= 1.0
    assert agreement["windows"] == len(families)
    assert set(agreement["per_family"]) == {family.value for family in config.AttackType}
    empty = explainability.attack_mechanic_agreement([], [])
    assert empty["windows"] == 0


# ---------------------------------------------------------------------------
# End-to-end harness
# ---------------------------------------------------------------------------


def test_harness_exports_every_experiment(tmp_path):
    settings = rx.RunSettings(
        seeds=(SEED,), flights_per_cell=1, days=3, attacks_per_family=2,
        ae_epochs=2, clf_epochs=6, loso_trees=40, latency_updates=8,
        output_dir=tmp_path, plots=True,
    )

    results = rx.run(settings)

    metrics_path = tmp_path / rx.METRICS_FILE
    assert metrics_path.is_file()
    exported = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert exported["banner"] == config.SAFETY_BANNER
    assert exported["seeds"] == [SEED]
    assert set(exported["experiments"]) == {experiment.id for experiment in config.EXPERIMENTS.values()}

    text = metrics_path.read_text(encoding="utf-8")
    for experiment in config.EXPERIMENTS.values():
        missing = [metric for metric in experiment.metrics if f'"{metric}"' not in text]
        assert not missing, (experiment.id, missing)

    for plot in (
        "e1_baseline_comparison.png", "e2_confusion_matrix.png", "e3_evasion_curves.png",
        "e5_adversarial_training.png", "e6_generalization.png", "e7_poisoning.png", "e8_latency.png",
    ):
        assert (tmp_path / plot).stat().st_size > 10_000, plot

    latency = results["experiments"]["E8"]["per_update_latency_ms"]["mean"]
    assert 0 < latency < config.MAX_PER_UPDATE_LATENCY_S * 1000.0

    # the aggregated shape carries mean/std/per_seed for numeric leaves
    recall = results["experiments"]["E1"]["xgboost"]["detection_rate"]
    assert set(recall) == {"mean", "std", "per_seed"} and len(recall["per_seed"]) == 1


def test_artifacts_directory_is_part_of_the_layout(tmp_path):
    layout = config.DataLayout.under(tmp_path)
    assert layout.artifacts == tmp_path / "artifacts"
    layout.create()
    assert layout.artifacts.is_dir()
