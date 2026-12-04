"""Reproducible multi-seed evaluation harness for experiments E1-E9 (PRD 4.3).

Runs the full pipeline per seed — sample data, attack injection, three split
strategies, window features, all detectors, the robustness lab and the fusion
layer — aggregates every metric over the seeds, writes
``data/artifacts/experiment_metrics.json`` and publication-ready PNG plots.

Each experiment answers its research question with honest out-of-sample
numbers: models are trained on the training split only, thresholds are
calibrated on clean validation windows, and every reported metric comes from
the untouched test split. Results are means and standard deviations over the
seeds; per-seed raw values ship in the same JSON.

Usage from the repository root::

    python -m scripts.run_experiments                 # all seeds, bootstrap data
    python -m scripts.run_experiments --seeds 42 7    # subset
    python -m scripts.run_experiments --dataset real  # real ADS-B files under data/raw

With ``--dataset auto`` (the default) real ADS-B files are used when any sit
in ``data/raw/opensky`` or ``data/raw/mendeley``, and the generator otherwise;
SkyShield's four attack families are simulated on whichever flights are used.
TEXBAT/OAKBAT feature tables in ``data/raw/texbat`` and ``data/raw/oakbat``
drive the GNSS experiments whenever they are present. The export records every
imported file with its SHA-256.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: plots are files, not windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy import stats as scipy_stats
from sklearn import __version__ as SKLEARN_VERSION

try:
    import mlflow
    import mlflow.sklearn  # noqa: F401
except ImportError:  # pragma: no cover - optional when running without MLOps extras
    mlflow = None
from torch import __version__ as TORCH_VERSION
from xgboost import __version__ as XGBOOST_VERSION

from ml_pipeline import (
    adversarial_lab,
    attack_simulator,
    config,
    datasets,
    explainability,
    features,
    fusion as fusion_module,
    gnss_module,
    ingestion,
    physics,
    splits,
)
from ml_pipeline.models import baselines, sequence_model
from scripts import generate_sample_data as generator

METRICS_FILE = "experiment_metrics.json"
FAMILY_NAMES = {int(label): config.TrackLabel(label).name.lower() for label in config.TrackLabel}
CLASS_ORDER = [int(label) for label in config.TrackLabel]
DATASET_CHOICES = ("auto", "bootstrap", "real")


@dataclass(frozen=True)
class RunSettings:
    """What the harness runs: data source, dataset size, seeds and training budgets."""

    seeds: tuple[int, ...] = config.EXPERIMENT_SEEDS
    flights_per_cell: int = 1
    days: int = 3
    attacks_per_family: int = 2
    min_track_messages: int = 280
    window_size: int = 30
    stride: int = 5
    ae_epochs: int = 5
    clf_epochs: int = 20
    clf_learning_rate: float = 2e-3
    hardening_epsilon: float = adversarial_lab.HARDENING_EPSILON
    loso_trees: int = 150
    target_far: float = config.TARGET_FALSE_ALARM_RATE
    output_dir: Path | None = None
    plots: bool = True
    latency_updates: int = 40
    dataset: str = "auto"
    """``auto`` uses real ADS-B files when there are any, ``bootstrap`` always generates."""
    raw_dir: Path | None = None
    """Where the real-data folders are looked up (``data/raw`` by default)."""
    attack_messages: int = 120
    """Upper bound on the messages per simulated attack."""
    label_map: tuple[tuple[int, str | None], ...] = ()
    """Overrides of ``datasets.MENDELEY_LABELS`` as ``(label, family or None)``."""


# ---------------------------------------------------------------------------
# Per-seed pipeline
# ---------------------------------------------------------------------------


@dataclass
class SeedContext:
    """Everything one seed's experiments share."""

    seed: int
    settings: RunSettings
    frame: pd.DataFrame
    gnss_frame: pd.DataFrame
    consistency: pd.DataFrame
    window: features.WindowConfig
    datasets: dict[str, features.WindowDataset]
    scaler: features.FeatureScaler
    scaled: dict[str, np.ndarray]
    sequences: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    binary: dict[str, np.ndarray]
    bounds: adversarial_lab.FeatureBounds
    scratch: Path
    """Where this seed's split files were written; removed once the context is gone."""
    dataset_kind: str = "bootstrap"
    gnss_batteries: dict[str, pd.DataFrame] = field(default_factory=dict)
    """TEXBAT/OAKBAT tracking records by battery; empty without such extracts."""
    scratch_owner: tempfile.TemporaryDirectory | None = None
    """Kept for its finalizer: it deletes ``scratch`` when the context is collected."""


def label_mapping(settings: RunSettings) -> dict[int, config.AttackType | None]:
    """The external label -> family table in force (the Mendeley default, overridden)."""
    mapping = dict(datasets.MENDELEY_LABELS)
    for code, family in settings.label_map:
        if family is None or family.lower() in ("none", "excluded", ""):
            mapping[code] = None
            continue
        match = next((member for member in config.AttackType if member.value == family.lower()), None)
        if match is None:
            raise ValueError(f"--label-map {code}={family}: no SkyShield family {family!r}; "
                             f"choose from {[member.value for member in config.AttackType]} or 'excluded'")
        mapping[code] = match
    return mapping


def dataset_kind(settings: RunSettings, real: datasets.RealData) -> str:
    """``"real"`` when the flights come from the imported files, else ``"bootstrap"``."""
    if settings.dataset not in DATASET_CHOICES:
        raise ValueError(f"unknown dataset choice {settings.dataset!r}; choose from {list(DATASET_CHOICES)}")
    if settings.dataset == "bootstrap":
        return "bootstrap"
    if real.has_adsb:
        return "real"
    if settings.dataset == "real":
        root = real.inventory.root
        raise ValueError(
            f"--dataset real, but no ADS-B file was found under {root / 'opensky'} or {root / 'mendeley'}; "
            "drop OpenSky or Mendeley exports there as CSV, JSON or Parquet"
        )
    return "bootstrap"


def check_usable(real: datasets.RealData, settings: RunSettings) -> list[str]:
    """Fail with every reason the imported flights cannot serve the experiments; return E6 warnings."""
    stats = datasets.survey(real.adsb.clean, window_size=settings.window_size,
                            min_track_messages=settings.min_track_messages)
    fatal, warnings_ = datasets.usability(stats, attacks_per_family=settings.attacks_per_family)
    if fatal:
        raise ValueError("the real ADS-B import cannot support the experiments:\n  - " + "\n  - ".join(fatal))
    return warnings_


def build_context(seed: int, settings: RunSettings, real: datasets.RealData | None = None) -> SeedContext:
    """Load, attack, ingest, split and featurize one seed's dataset."""
    config.set_global_seeds(seed)
    if real is None:
        real = datasets.load(settings.raw_dir, label_mapping(settings))
    kind = dataset_kind(settings, real)
    if kind == "real":
        clean = real.adsb.clean
        # recorded flights have no GNSS twin: a simulated receiver gives the
        # cross-source stream something to compare each reported position with
        gnss_clean = datasets.gnss_reference(clean, seed)
    else:
        sample = generator.generate(
            generator.GeneratorConfig(seed=seed, flights_per_cell=settings.flights_per_cell, days=settings.days)
        )
        clean = ingestion.ingest(sample.adsb).frame
        gnss_clean = sample.gnss

    # the four SkyShield families, simulated on whichever flights are used
    attacked = attack_simulator.simulate(
        clean,
        attack_simulator.AttackSettings(
            seed=seed,
            attacks_per_family=settings.attacks_per_family,
            min_track_messages=settings.min_track_messages,
            attack_messages=settings.attack_messages,
        ),
    )
    frame = ingestion.ingest(attacked.frame).frame
    if kind == "real" and len(real.adsb.attacked):
        # the dataset's own injected rows ride along with their mapped families
        frame = pd.concat([frame, real.adsb.attacked], ignore_index=True, sort=False)

    gnss_frame = gnss_module.simulate_spoofing(gnss_clean, gnss_module.SpoofingSettings(seed=seed)).frame
    consistency = gnss_module.cross_source_consistency(frame, gnss_frame)

    # the split files live exactly as long as the context that was built from them
    scratch = tempfile.TemporaryDirectory(prefix=f"skyshield-e{seed}-", ignore_cleanup_errors=True)
    window = features.WindowConfig(window_size=settings.window_size, stride=settings.stride)
    parts = load_strategy_splits(frame, config.SplitStrategy.FLIGHT, seed, Path(scratch.name))

    datasets_by_split = {name: features.build_windows(part, window) for name, part in parts.items()}
    scaler = features.FeatureScaler.fit(datasets_by_split["train"])
    scaled = {name: scaler.transform_tabular(dataset.tabular) for name, dataset in datasets_by_split.items()}
    sequences = {name: scaler.transform_sequence(dataset.sequences) for name, dataset in datasets_by_split.items()}
    labels = {name: dataset.tabular["label"].to_numpy() for name, dataset in datasets_by_split.items()}
    binary = {name: baselines.binary_targets(labels[name]) for name in datasets_by_split}
    bounds = adversarial_lab.FeatureBounds.from_clean(sequences["train"][labels["train"] == 0])
    return SeedContext(
        seed=seed, settings=settings, frame=frame, gnss_frame=gnss_frame, consistency=consistency,
        window=window, datasets=datasets_by_split, scaler=scaler, scaled=scaled, sequences=sequences,
        labels=labels, binary=binary, bounds=bounds, scratch=Path(scratch.name),
        dataset_kind=kind, gnss_batteries=real.gnss, scratch_owner=scratch,
    )


def load_strategy_splits(frame, strategy: config.SplitStrategy, seed: int, directory: Path) -> dict:
    """Write and load one strategy's splits into ``directory``."""
    output = directory / strategy.value
    splits.write_splits(frame, output, strategy, seed=seed)
    return splits.load_splits(output)


def _guard(labels: np.ndarray, name: str) -> str | None:
    """Reason a stage cannot run on this split, or None when it can."""
    if not (labels > 0).any():
        return f"no attacked windows in {name}"
    return None


def _skipped(keys: tuple[str, ...], reason: str, **constant) -> dict:
    """A stage's full schema with NaN metrics and the reason it could not run.

    Evaluated entries carry the same keys with ``skipped: None``, so per-seed
    results always merge, aggregate and plot regardless of which stages a
    seed's split allowed.
    """
    entry = {key: float("nan") for key in keys}
    entry.update(constant)
    entry["skipped"] = reason
    return entry


def _evaluated(metrics: dict, **constant) -> dict:
    entry = dict(metrics)
    entry.update(constant)
    entry["skipped"] = None
    return entry


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def run_e1_e2_e9(context: SeedContext) -> dict:
    """Baseline comparison (E1), family breakdown (E2) and explanation sanity (E9)."""
    settings = context.settings
    train_binary, train_multi = context.binary["train"], context.labels["train"]
    test_binary, test_multi = context.binary["test"], context.labels["test"]
    # Named frames so SHAP can attribute real feature names (E9).
    train_features = pd.DataFrame(context.scaled["train"], columns=list(features.WINDOW_FEATURES))
    test_features = pd.DataFrame(context.scaled["test"], columns=list(features.WINDOW_FEATURES))

    rf = baselines.train_baseline(baselines.RANDOM_FOREST, baselines.BINARY_TASK, train_features, train_binary, seed=context.seed)
    xgb = baselines.train_baseline(baselines.XGBOOST, baselines.BINARY_TASK, train_features, train_binary, seed=context.seed)
    lgbm = baselines.train_baseline(baselines.LIGHTGBM, baselines.BINARY_TASK, train_features, train_binary, seed=context.seed)

    ae, _ = sequence_model.train_autoencoder(
        context.sequences["train"][train_binary == 0], epochs=settings.ae_epochs, seed=context.seed
    )
    clf, _ = sequence_model.train_classifier(
        context.sequences["train"], train_multi,
        epochs=settings.clf_epochs, learning_rate=settings.clf_learning_rate, seed=context.seed,
    )

    # Thresholds for the non-probability scores: calibrated on clean validation windows.
    ae_val = sequence_model.autoencoder_errors(ae, context.sequences["val"][context.binary["val"] == 0])
    ae_threshold = fusion_module.threshold_at_far(ae_val, settings.target_far)

    scores = {
        "random_forest": rf.probabilities(context.scaled["test"])[:, 1],
        "xgboost": xgb.probabilities(context.scaled["test"])[:, 1],
        "lightgbm": lgbm.probabilities(context.scaled["test"])[:, 1],
        "lstm_classifier": 1.0 - sequence_model.classifier_probabilities(clf, context.sequences["test"])[:, 0],
        "lstm_autoencoder": sequence_model.autoencoder_errors(ae, context.sequences["test"]),
    }
    e1 = {
        name: baselines.detection_metrics(test_binary, score, threshold=ae_threshold if name == "lstm_autoencoder" else 0.5)
        for name, score in scores.items()
    }

    rf_multi = baselines.train_baseline(baselines.RANDOM_FOREST, baselines.MULTICLASS_TASK, context.scaled["train"], train_multi, seed=context.seed)
    xgb_multi = baselines.train_baseline(baselines.XGBOOST, baselines.MULTICLASS_TASK, context.scaled["train"], train_multi, seed=context.seed)
    lgbm_multi = baselines.train_baseline(baselines.LIGHTGBM, baselines.MULTICLASS_TASK, context.scaled["train"], train_multi, seed=context.seed)
    e2 = {}
    full_classes = np.asarray(CLASS_ORDER, dtype="int64")
    for name, model in (("random_forest", rf_multi), ("xgboost", xgb_multi), ("lightgbm", lgbm_multi)):
        raw_prob = model.probabilities(context.scaled["test"])
        predicted = model.classes[np.argmax(raw_prob, axis=1)]
        full_prob = np.zeros((len(raw_prob), len(full_classes)), dtype="float64")
        for col, cls_label in enumerate(model.classes):
            full_prob[:, int(cls_label)] = raw_prob[:, col]
        e2[name] = baselines.multiclass_metrics(test_multi, predicted, full_prob, full_classes)
    probability = sequence_model.classifier_probabilities(clf, context.sequences["test"])
    if probability.shape[1] < len(full_classes):
        padded = np.zeros((len(probability), len(full_classes)), dtype="float64")
        padded[:, : probability.shape[1]] = probability
        probability = padded
    e2["lstm_classifier"] = baselines.multiclass_metrics(test_multi, np.argmax(probability, axis=1), probability, full_classes)

    attacked_test = np.flatnonzero(test_binary == 1)
    if len(attacked_test) == 0:
        e9 = explainability.attack_mechanic_agreement([], [])
    else:
        explanations = explainability.explain_tabular(xgb, context.datasets["test"].tabular.iloc[attacked_test])
        families = [config.AttackType[FAMILY_NAMES[int(value)].upper()] for value in test_multi[attacked_test]]
        e9 = explainability.attack_mechanic_agreement(explanations, families)

    return {"E1": e1, "E2": e2, "E9": e9, "_models": {"rf_binary": rf, "xgb_binary": xgb, "clf": clf, "ae": ae}}


E3_KEYS = ("clean_recall", "attacked_recall", "attack_success_rate")


def run_e3(context: SeedContext, models: dict) -> dict:
    """Adaptive adversary (RQ1): evasion against the sequence detector."""
    clf = models["clf"]
    attacked = context.sequences["test"][context.binary["test"] == 1]
    slice_names = [f"{attack}_eps{epsilon}" for attack in ("fgsm", "pgd") for epsilon in adversarial_lab.ATTACK_BUDGETS]
    slice_names += ["temporal_shift", "time_warp"]
    reason = _guard(context.binary["test"], "test")
    if reason:
        return {name: _skipped(E3_KEYS, reason, **({"epsilon": float(name.rsplit("_eps", 1)[1])} if "_eps" in name else {}))
                for name in slice_names}

    detected_before = np.argmax(sequence_model.classifier_probabilities(clf, attacked), axis=1) > 0
    clean_recall = float(detected_before.mean())

    def evasion_result(adversarial: np.ndarray) -> dict:
        detected_after = np.argmax(sequence_model.classifier_probabilities(clf, adversarial), axis=1) > 0
        evaded = int((detected_before & ~detected_after).sum())
        return {
            "clean_recall": clean_recall,
            "attacked_recall": float(detected_after.mean()),
            "attack_success_rate": float(evaded / max(int(detected_before.sum()), 1)),
        }

    results = {}
    for attack_name, attack in (("fgsm", adversarial_lab.fgsm), ("pgd", adversarial_lab.pgd)):
        for epsilon in adversarial_lab.ATTACK_BUDGETS:
            results[f"{attack_name}_eps{epsilon}"] = _evaluated(
                evasion_result(attack(clf, attacked, epsilon, context.bounds)), epsilon=float(epsilon)
            )
    results["temporal_shift"] = _evaluated(evasion_result(adversarial_lab.temporal_shift(attacked)))
    results["time_warp"] = _evaluated(evasion_result(adversarial_lab.time_warp(attacked)))
    return results


E4_KEYS = ("detection_recall", "false_alarm_rate", "threshold")


def run_e4(context: SeedContext, models: dict) -> dict:
    """Physics ablation (RQ2): the fused detector with and without physics evidence."""
    settings = context.settings
    xgb = models["xgb_binary"]
    tabular = context.datasets
    physics_risk = {name: physics.assess_windows(dataset.tabular)["physics_risk"].to_numpy() for name, dataset in tabular.items()}
    cross = {
        name: fusion_module.cross_source_window_scores(dataset.tabular, context.consistency, context.window.window_size)
        for name, dataset in tabular.items()
    }
    ml = {name: xgb.probabilities(context.scaled[name])[:, 1] for name in tabular}
    components = {name: fusion_module.make_components(ml[name], physics_risk[name], cross[name]) for name in tabular}

    try:
        fusion = fusion_module.FusionModel.fit(
            components["train"], context.binary["train"], components["val"], context.binary["val"],
            method=fusion_module.ISOTONIC, target_far=settings.target_far,
        )
        # The ablation variant trains with the physics evidence disabled everywhere,
        # so its coefficients never rely on it.
        zeroed = {name: frame.assign(physics=0.0) for name, frame in components.items()}
        fusion_no_physics = fusion_module.FusionModel.fit(
            zeroed["train"], context.binary["train"], zeroed["val"], context.binary["val"],
            method=fusion_module.ISOTONIC, target_far=settings.target_far,
        )
    except ValueError as error:  # a split without both classes cannot calibrate
        reason = f"fusion could not be fitted: {error}"
        return {
            "E4": {name: _skipped(E4_KEYS, reason) for name in ("ml_only", "fusion_without_physics", "fusion_with_physics")},
            "_fusion": None,
            "_components": components,
        }

    variants = {
        "ml_only": (ml["test"], fusion_module.threshold_at_far(ml["val"][context.binary["val"] == 0], settings.target_far)),
        "fusion_without_physics": (fusion_no_physics.probabilities(zeroed["test"]), fusion_no_physics.threshold),
        "fusion_with_physics": (fusion.probabilities(components["test"]), fusion.threshold),
    }
    e4 = {
        name: _evaluated(
            {
                "detection_recall": metrics["detection_rate"],
                "false_alarm_rate": metrics["false_alarm_rate"],
                "threshold": metrics["threshold"],
            },
        )
        for name, (score, threshold) in variants.items()
        for metrics in [baselines.detection_metrics(context.binary["test"], score, threshold=threshold)]
    }
    return {"E4": e4, "_fusion": fusion, "_components": components}


E5_KEYS = ("robust_accuracy", "clean_accuracy", "training_wall_time_s")


def run_e5(context: SeedContext, models: dict) -> dict:
    """Adversarial training (RQ3): hardening against the PGD adversary."""
    settings = context.settings
    attacked_test = context.sequences["test"][context.binary["test"] == 1]
    clean_test = context.sequences["test"][context.binary["test"] == 0]
    reason = _guard(context.binary["test"], "test")
    if reason:
        return {
            "standard": _skipped(E5_KEYS, reason),
            "hardened": _skipped(E5_KEYS, reason),
            "hardening_epsilon": float(settings.hardening_epsilon),
        }

    def evaluate(model) -> dict:
        adversarial = adversarial_lab.pgd(model, attacked_test, settings.hardening_epsilon, context.bounds)
        robust = np.argmax(sequence_model.classifier_probabilities(model, adversarial), axis=1) > 0
        clean = np.argmax(sequence_model.classifier_probabilities(model, clean_test), axis=1) == 0
        return {"robust_accuracy": float(robust.mean()), "clean_accuracy": float(clean.mean())}

    started = time.perf_counter()
    standard, _ = sequence_model.train_classifier(
        context.sequences["train"], context.labels["train"],
        epochs=settings.clf_epochs, learning_rate=settings.clf_learning_rate, seed=context.seed,
    )
    standard_seconds = time.perf_counter() - started
    started = time.perf_counter()
    hardened, _, _ = adversarial_lab.adversarial_training(
        context.sequences["train"], context.labels["train"], settings.hardening_epsilon, context.bounds,
        epochs=settings.clf_epochs, learning_rate=settings.clf_learning_rate, seed=context.seed,
    )
    hardened_seconds = time.perf_counter() - started
    return {
        "standard": _evaluated(evaluate(standard), training_wall_time_s=float(standard_seconds)),
        "hardened": _evaluated(evaluate(hardened), training_wall_time_s=float(hardened_seconds)),
        "hardening_epsilon": float(settings.hardening_epsilon),
    }


E6_KEYS = ("f1", "pr_auc", "detection_rate", "false_alarm_rate", "attacked_windows", "clean_windows", "f1_drop", "pr_auc_drop")


def run_e6(context: SeedContext) -> dict:
    """Cross-region and cross-time generalization (RQ4)."""
    settings = context.settings
    in_domain = run_e6_model(context.datasets, context.scaler, context.seed, settings)

    results = {"in_domain": in_domain}
    for strategy in (config.SplitStrategy.CROSS_REGION, config.SplitStrategy.CROSS_TIME):
        try:
            parts = load_strategy_splits(context.frame, strategy, context.seed, context.scratch)
        except ValueError as error:
            # a capture too small to hold out whole regions or days: recorded, not fatal
            results[strategy.value] = _skipped(E6_KEYS, str(error))
            continue
        datasets = {name: features.build_windows(part, context.window) for name, part in parts.items()}
        reason = _guard(datasets["train"].tabular["label"].to_numpy(), f"{strategy.value} train")
        if reason is None and not baselines.binary_targets(datasets["test"].tabular["label"].to_numpy()).any():
            reason = "no attacked windows in the test split"
        results[strategy.value] = (
            run_e6_model(datasets, context.scaler, context.seed, settings) if reason is None
            else _skipped(E6_KEYS, reason)
        )
    for entry in results.values():
        if entry.get("skipped") is None:
            entry["f1_drop"] = float(in_domain["f1"] - entry["f1"]) if entry is not in_domain else float("nan")
            entry["pr_auc_drop"] = float(in_domain["pr_auc"] - entry["pr_auc"]) if entry is not in_domain else float("nan")
    in_domain["f1_drop"] = 0.0
    in_domain["pr_auc_drop"] = 0.0
    return results


def run_e6_model(datasets: dict, scaler: features.FeatureScaler, seed: int, settings: RunSettings) -> dict:
    """Binary detector trained and tested on one strategy's splits.

    The scaler stays the in-domain one on purpose: serving will not re-fit
    normalization for unseen regions, so the drop E6 measures includes that.
    """
    scaled = {name: scaler.transform_tabular(dataset.tabular) for name, dataset in datasets.items()}
    labels = {name: baselines.binary_targets(datasets[name].tabular["label"].to_numpy()) for name in datasets}
    if len(np.unique(labels["train"])) < 2:
        return _skipped(E6_KEYS, "single-class training split")
    model = baselines.train_baseline(baselines.XGBOOST, baselines.BINARY_TASK, scaled["train"], labels["train"], seed=seed)
    metrics = baselines.detection_metrics(labels["test"], model.probabilities(scaled["test"])[:, 1])
    return _evaluated(
        {
            "f1": metrics["macro_f1"],
            "pr_auc": metrics["pr_auc"],
            "detection_rate": metrics["detection_rate"],
            "false_alarm_rate": metrics["false_alarm_rate"],
            "attacked_windows": metrics["attacked_windows"],
            "clean_windows": metrics["clean_windows"],
            "f1_drop": float("nan"),
            "pr_auc_drop": float("nan"),
        }
    )


E7_KEYS = ("detection_rate", "detection_rate_drop", "actual_poison_rate", "flipped", "removed_rows", "removed_clean_share")


def run_e7(context: SeedContext, models: dict) -> dict:
    """Poisoning and sanitization (RQ5) at the configured poison rates."""
    xgb_template = models["xgb_binary"]
    test_binary = context.binary["test"]
    baseline = baselines.detection_metrics(
        test_binary, xgb_template.probabilities(context.scaled["test"])[:, 1]
    )["detection_rate"]

    results = {}
    for rate in config.POISON_RATES:
        poisoned_labels, report = adversarial_lab.poison_labels(context.labels["train"], rate, context.seed)
        if report.flipped == 0:
            entry = {
                "poisoned": _skipped(E7_KEYS, "no attacked windows available to poison"),
                "sanitized": _skipped(E7_KEYS, "no attacked windows available to poison"),
                "clean_baseline": float(baseline),
            }
        else:
            poisoned = baselines.train_baseline(
                baselines.XGBOOST, baselines.BINARY_TASK, context.scaled["train"], baselines.binary_targets(poisoned_labels),
                seed=context.seed,
            )
            poisoned_rate = baselines.detection_metrics(test_binary, poisoned.probabilities(context.scaled["test"])[:, 1])["detection_rate"]

            keep, sanitization = adversarial_lab.sanitize_training(context.datasets["train"].tabular, poisoned_labels)
            sanitized = baselines.train_baseline(
                baselines.XGBOOST, baselines.BINARY_TASK, context.scaled["train"][keep],
                baselines.binary_targets(poisoned_labels[keep]), seed=context.seed,
            )
            sanitized_rate = baselines.detection_metrics(
                test_binary, sanitized.probabilities(context.scaled["test"])[:, 1]
            )["detection_rate"]
            entry = {
                "poisoned": _evaluated(
                    {
                        "detection_rate": poisoned_rate,
                        "detection_rate_drop": float(baseline - poisoned_rate),
                        "actual_poison_rate": report.actual_rate,
                        "flipped": report.flipped,
                        "removed_rows": float("nan"),
                        "removed_clean_share": float("nan"),
                    }
                ),
                "sanitized": _evaluated(
                    {
                        "detection_rate": sanitized_rate,
                        "detection_rate_drop": float(baseline - sanitized_rate),
                        "actual_poison_rate": report.actual_rate,
                        "flipped": float("nan"),
                        "removed_rows": sanitization["removed"],
                        "removed_clean_share": sanitization["removed_clean_share"],
                    }
                ),
                "clean_baseline": float(baseline),
            }
        results[f"rate{rate}"] = entry
    return results


E8_KEYS = (
    "per_update_latency_ms", "latency_p95_ms", "latency_p99_ms", "throughput_tracks_per_s",
    "peak_ram_mb", "cpu_utilization_percent", "updates_measured", "budget_ms",
)


def run_e8(context: SeedContext, models: dict, fusion) -> dict:
    """System latency (single-track update) and resource use."""
    xgb = models["xgb_binary"]
    frame = context.frame
    track_ids = [identity for identity, rows in frame.groupby("icao24") if len(rows) >= context.window.window_size + 5]
    if fusion is None:
        return _skipped(E8_KEYS, "fusion unavailable for this seed")
    if not track_ids:
        return _skipped(E8_KEYS, "no track long enough for a full window")

    process = psutil.Process()
    psutil.cpu_percent(interval=None)  # first call primes the sampler
    latencies, cpu_samples = [], []
    peak_rss = process.memory_info().rss
    updates = 0
    for identity in track_ids:
        if updates >= context.settings.latency_updates:
            break
        track = frame.loc[frame["icao24"] == identity].sort_values("timestamp")
        for cut in range(context.window.window_size, len(track), max(len(track) // 2, 1)):
            if updates >= context.settings.latency_updates:
                break
            prefix = track.iloc[:cut]
            started = time.perf_counter()
            dataset = features.build_windows(prefix, context.window)
            if len(dataset.tabular) == 0:
                continue
            row = dataset.tabular.tail(1)
            physics_risk = physics.assess_windows(row)["physics_risk"].to_numpy()
            cross = fusion_module.cross_source_window_scores(row, context.consistency, context.window.window_size)
            ml = xgb.probabilities(context.scaler.transform_tabular(row))[:, 1]
            components = fusion_module.make_components(ml, physics_risk, cross)
            fusion.risk(components)
            fusion.confidence(components)
            latencies.append((time.perf_counter() - started) * 1000.0)
            cpu_samples.append(psutil.cpu_percent(interval=None))
            peak_rss = max(peak_rss, process.memory_info().rss)
            updates += 1

    latencies = np.asarray(latencies)
    return _evaluated(
        {
            "per_update_latency_ms": float(latencies.mean()),
            "latency_p95_ms": float(np.percentile(latencies, 95)),
            "latency_p99_ms": float(np.percentile(latencies, 99)),
            "throughput_tracks_per_s": float(1000.0 / latencies.mean()),
            "peak_ram_mb": float(peak_rss / 1e6),
            "cpu_utilization_percent": float(np.mean(cpu_samples)),
            "updates_measured": int(updates),
            "budget_ms": float(config.MAX_PER_UPDATE_LATENCY_S * 1000.0),
        }
    )


def _loso_summary(loso: gnss_module.LosoResult) -> dict:
    return {
        "roc_auc": loso.aggregate["mean_roc_auc"],
        "recall": loso.aggregate["mean_recall"],
        "false_alarm_rate": loso.aggregate["mean_false_alarm_rate"],
        "evaluable_folds": loso.aggregate["evaluable_folds"],
        "total_folds": loso.aggregate["total_folds"],
    }


def run_gnss(context: SeedContext) -> dict:
    """GNSS leave-one-scenario-out numbers ride along for the report (F5 scope).

    With TEXBAT/OAKBAT extracts each battery is scored leave-one-scenario-out,
    and a detector trained on one battery is applied unchanged to the other:
    the cross-battery test the PRD asks for. Without them, the scenarios
    simulated from clean records stand in.
    """
    settings = context.settings
    if not context.gnss_batteries:
        loso = gnss_module.train_spoofing_detector(
            context.gnss_frame, seed=context.seed, n_estimators=settings.loso_trees
        )
        return {"source": config.DataSource.SIMULATED_CLEAN.value, "loso": {"simulated": _loso_summary(loso)}}

    results: dict = {"source": config.DataSource.REAL_RECORDED.value, "loso": {}, "cross_battery": {}}
    detectors: dict[str, gnss_module.GnssSpoofingDetector] = {}
    for name, records in sorted(context.gnss_batteries.items()):
        loso = gnss_module.train_spoofing_detector(records, seed=context.seed, n_estimators=settings.loso_trees)
        results["loso"][name] = _loso_summary(loso)
        detectors[name] = loso.detector
    for trained_on in sorted(detectors):
        for tested_on in sorted(detectors):
            if trained_on != tested_on:
                results["cross_battery"][f"{trained_on}_to_{tested_on}"] = detectors[trained_on].evaluate(
                    context.gnss_batteries[tested_on]
                )
    return results


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------


def significance_test(
    a_scores: list[float],
    b_scores: list[float],
    label_a: str = "baseline",
    label_b: str = "improved",
) -> dict:
    """Paired Wilcoxon signed-rank test between two per-seed score lists.

    Returns: p_value, significant (p < 0.05), n_seeds, caveat.
    With only 5 seeds the test has low power — always report the caveat.
    """
    pairs = [(a, b) for a, b in zip(a_scores, b_scores) if np.isfinite(a) and np.isfinite(b)]
    n = len(pairs)
    if n < 2:
        return {
            "label_a": label_a,
            "label_b": label_b,
            "p_value": None,
            "significant": None,
            "n_seeds": n,
            "caveat": "too few seeds",
        }
    clean_a = [a for a, _ in pairs]
    clean_b = [b for _, b in pairs]
    diff = [b - a for a, b in pairs]
    if all(d == 0 for d in diff):
        return {
            "label_a": label_a,
            "label_b": label_b,
            "p_value": 1.0,
            "significant": False,
            "n_seeds": n,
            "caveat": "no difference between conditions",
        }
    _, p = scipy_stats.wilcoxon(clean_a, clean_b, alternative="two-sided")
    return {
        "label_a": label_a,
        "label_b": label_b,
        "p_value": round(float(p), 4),
        "significant": bool(p < 0.05),
        "n_seeds": n,
        "caveat": f"n={n} seeds; low statistical power — treat as indicative only",
    }


def _combine(leaves: list) -> object:
    """Merge per-seed values: numbers get mean/std, dicts recurse, the rest pass through."""
    numeric = [value for value in leaves if not isinstance(value, bool) and isinstance(value, (int, float, np.floating, np.integer))]
    if leaves and len(numeric) == len(leaves):
        values = [float(value) for value in leaves]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices yield NaN statistics
            return {"mean": float(np.nanmean(values)), "std": float(np.nanstd(values)), "per_seed": values}
    if leaves and all(isinstance(value, dict) for value in leaves) and all(set(value) == set(leaves[0]) for value in leaves):
        return {key: _combine([value[key] for value in leaves]) for key in leaves[0]}
    if leaves and all(isinstance(value, list) for value in leaves):
        shapes = [np.asarray(value).shape for value in leaves]
        if all(shape == shapes[0] for shape in shapes):
            stacked = np.asarray(leaves, dtype="float64")
            return {"mean": np.nan_to_num(np.nanmean(stacked, axis=0)).tolist(), "per_seed": leaves}
    return leaves if len(leaves) > 1 else leaves[0]


def jsonable(value):
    """Recursively convert numpy containers to plain JSON types."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return float(value) if isinstance(value, np.floating) else int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def assert_coverage(experiments: dict) -> None:
    """Fail loudly if any experiment lost its required metrics."""
    required = {experiment.id: experiment.metrics for experiment in config.EXPERIMENTS.values()}
    for experiment_id, metrics in required.items():
        if experiment_id not in experiments:
            raise AssertionError(f"{experiment_id} missing from the results")
    text = json.dumps(jsonable(experiments), default=str)
    for experiment_id, metrics in required.items():
        missing = [metric for metric in metrics if f'"{metric}"' not in text]
        if missing:
            raise AssertionError(f"{experiment_id} lost the metrics {missing}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _mean(container: object, *path) -> float:
    node = container
    for key in path:
        node = node[key]
    return float(node["mean"]) if isinstance(node, dict) and "mean" in node else float(node)


def make_plots(experiments: dict, directory: Path) -> list[Path]:
    """Publication-ready PNG summaries of the headline results."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    plt.rcParams.update({"figure.dpi": 200, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # E1: baseline comparison.
    e1 = experiments["E1"]
    names = [name for name in e1 if not name.startswith("_") and isinstance(e1[name], dict) and "precision" in e1[name]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for axis, (metric, title) in zip(axes, [("precision", "Precision"), ("detection_rate", "Recall (detection rate)")]):
        axis.bar(range(len(names)), [_safe(e1[name], metric) for name in names], color="#3b6ea5")
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels([name.replace("_", "\n") for name in names], fontsize=7)
        axis.set_ylim(0, 1)
        axis.set_title(title)
    fig.suptitle("E1 - Baseline anomaly detection (test split, mean over seeds)")
    fig.tight_layout()
    path = directory / "e1_baseline_comparison.png"
    fig.savefig(path); plt.close(fig); written.append(path)

    # E2: confusion matrix of the XGBoost family classifier.
    e2 = experiments["E2"]["xgboost"]["confusion_matrix"]
    if isinstance(e2, dict) and "mean" in e2:
        matrix = np.asarray(e2["mean"], dtype="float64")
    elif isinstance(e2, list) and e2 and isinstance(e2[0], list) and isinstance(e2[0][0], list):
        matrix = np.mean([np.asarray(m, dtype="float64") for m in e2 if np.asarray(m).shape == (len(CLASS_ORDER), len(CLASS_ORDER))], axis=0)
    else:
        matrix = np.asarray(e2, dtype="float64")
    support = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, np.where(support == 0, 1, support))
    fig, axis = plt.subplots(figsize=(4.2, 3.6))
    image = axis.imshow(normalised, vmin=0, vmax=1, cmap="Blues")
    axis.set_xticks(range(len(CLASS_ORDER)), [FAMILY_NAMES[label] for label in CLASS_ORDER], rotation=30, ha="right", fontsize=7)
    axis.set_yticks(range(len(CLASS_ORDER)), [FAMILY_NAMES[label] for label in CLASS_ORDER], fontsize=7)
    for row in range(len(CLASS_ORDER)):
        for column in range(len(CLASS_ORDER)):
            axis.text(column, row, f"{normalised[row, column]:.2f}", ha="center", va="center", fontsize=6)
    axis.set_title("E2 - Attack-family confusion (row-normalised)")
    axis.grid(False)
    fig.colorbar(image, fraction=0.046)
    fig.tight_layout()
    path = directory / "e2_confusion_matrix.png"
    fig.savefig(path); plt.close(fig); written.append(path)

    # E3: evasion curves.
    e3 = experiments["E3"]
    fig, axis = plt.subplots(figsize=(5, 3.4))
    for attack, colour in (("fgsm", "#3b6ea5"), ("pgd", "#c2571a")):
        points = sorted(
            (float(key[len(attack) + 4:]), _safe(e3[key], "attacked_recall"))
            for key in e3 if key.startswith(f"{attack}_eps") and isinstance(e3[key], dict)
        )
        points = [(epsilon, recall) for epsilon, recall in points if np.isfinite(recall)]
        if points:
            axis.plot(*zip(*points), marker="o", label=attack.upper(), color=colour)
    temporal = [key for key in ("temporal_shift", "time_warp") if key in e3 and isinstance(e3[key], dict)]
    for key in temporal:
        recall = _safe(e3[key], "attacked_recall")
        if np.isfinite(recall):
            axis.axhline(recall, linestyle="--", linewidth=1, label=key.replace("_", " "), color=f"#6a6a6a")
    axis.set_xlabel("perturbation budget epsilon (L-inf, standardized)")
    axis.set_ylabel("recall under attack")
    axis.set_ylim(0, 1)
    axis.set_title("E3 - Adaptive adversary vs. the sequence detector")
    if axis.get_legend_handles_labels()[0]:
        axis.legend(fontsize=7)
    else:  # E3 was skipped: the test split holds no attacked window to attack
        skip = next((entry["skipped"] for entry in e3.values() if isinstance(entry, dict) and entry.get("skipped")), None)
        axis.text(0.5, 0.5, f"E3 not evaluated\n{skip or 'no attacked windows in the test split'}", transform=axis.transAxes,
                  ha="center", va="center", fontsize=8, color="#6a6a6a")
    fig.tight_layout()
    path = directory / "e3_evasion_curves.png"
    fig.savefig(path); plt.close(fig); written.append(path)

    # E5: adversarial training.
    e5 = experiments["E5"]
    variants = ["standard", "hardened"]
    fig, axis = plt.subplots(figsize=(4.6, 3.4))
    width = 0.35
    for offset, metric, label, colour in ((-width / 2, "robust_accuracy", "robust accuracy (PGD)", "#c2571a"),
                                          (width / 2, "clean_accuracy", "clean accuracy", "#3b6ea5")):
        bars = [(index, _safe(e5[variant], metric)) for index, variant in enumerate(variants)
                if np.isfinite(_safe(e5[variant], metric))]
        axis.bar([index + offset for index, _ in bars], [value for _, value in bars], width, label=label, color=colour)
    axis.set_xticks(range(len(variants)), variants)
    axis.set_ylim(0, 1)
    axis.set_title("E5 - Adversarial training (RQ3)")
    axis.legend(fontsize=7)
    fig.tight_layout()
    path = directory / "e5_adversarial_training.png"
    fig.savefig(path); plt.close(fig); written.append(path)

    # E6: generalization.
    e6 = experiments["E6"]
    strategies = [
        key for key in ("in_domain", "cross_region", "cross_time")
        if key in e6 and isinstance(e6[key], dict) and np.isfinite(_safe(e6[key], "f1"))
    ]
    fig, axis = plt.subplots(figsize=(4.6, 3.4))
    axis.bar(range(len(strategies)), [_safe(e6[name], "f1") for name in strategies], color="#3b6ea5")
    axis.set_xticks(range(len(strategies)), [name.replace("_", "\n") for name in strategies], fontsize=7)
    axis.set_ylim(0, 1)
    axis.set_ylabel("binary F1")
    axis.set_title("E6 - Generalization to unseen regions and days")
    fig.tight_layout()
    path = directory / "e6_generalization.png"
    fig.savefig(path); plt.close(fig); written.append(path)

    # E7: poisoning and sanitization.
    e7 = experiments["E7"]
    rates = sorted(key for key in e7 if key.startswith("rate") and isinstance(e7[key], dict) and "poisoned" in e7[key])
    fig, axis = plt.subplots(figsize=(5, 3.4))
    for variant, colour, label in (("poisoned", "#c2571a", "poisoned training"),
                                   ("sanitized", "#3b6ea5", "outlier-filtered retraining")):
        pairs = [
            (e7[key][variant]["actual_poison_rate"]["mean"], e7[key][variant]["detection_rate"]["mean"])
            for key in rates
            if np.isfinite(e7[key][variant]["detection_rate"]["mean"])
        ]
        if pairs:
            axis.plot(*zip(*sorted(pairs)), marker="o", label=label, color=colour)
    baseline = e7[rates[0]]["clean_baseline"]["mean"] if rates else None
    if baseline is not None and np.isfinite(baseline):
        axis.axhline(baseline, linestyle="--", linewidth=1, color="#6a6a6a", label="clean training baseline")
    axis.set_xlabel("actual poison rate (share of training labels flipped)")
    axis.set_ylabel("detection rate on clean test")
    axis.set_ylim(0, 1)
    axis.set_title("E7 - Data poisoning and sanitization (RQ5)")
    axis.legend(fontsize=7)
    fig.tight_layout()
    path = directory / "e7_poisoning.png"
    fig.savefig(path); plt.close(fig); written.append(path)

    # E8: latency per seed.
    e8 = experiments["E8"]
    latency_node = e8.get("per_update_latency_ms")
    if isinstance(latency_node, dict) and "per_seed" in latency_node:
        values = [value for value in latency_node["per_seed"] if np.isfinite(value)]
        fig, axis = plt.subplots(figsize=(4.6, 3.4))
        axis.bar([str(seed) for seed in range(1, len(values) + 1)], values, color="#3b6ea5")
        axis.axhline(latency_node["mean"], color="#c2571a", linewidth=1, label="mean")
        axis.axhline(_safe(e8, "budget_ms"), linestyle="--", color="#6a6a6a", linewidth=1, label="1 s budget")
        axis.set_xlabel("evaluated seed")
        axis.set_ylabel("mean per-update latency (ms)")
        axis.set_title("E8 - Single-track update latency")
        axis.legend(fontsize=7)
        fig.tight_layout()
        path = directory / "e8_latency.png"
        fig.savefig(path); plt.close(fig); written.append(path)

    return written


def _safe(container: object, metric: str) -> float:
    """Fetch a metric that may be raw or wrapped in {mean, std, per_seed}."""
    if not isinstance(container, dict):
        raise KeyError(metric)
    value = container.get(metric, container.get("mean", {}).get(metric) if isinstance(container.get("mean"), dict) else None)
    if value is None:
        raise KeyError(metric)
    return float(value["mean"]) if isinstance(value, dict) and "mean" in value else float(value)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run(settings: RunSettings | None = None) -> dict:
    """Run every experiment for every seed, aggregate, and export the artifacts."""
    settings = settings if settings is not None else RunSettings()
    output_dir = Path(settings.output_dir) if settings.output_dir else config.DATA.artifacts
    output_dir.mkdir(parents=True, exist_ok=True)

    real = datasets.load(settings.raw_dir, label_mapping(settings))  # read and hashed once for every seed
    kind = dataset_kind(settings, real)
    e6_warnings = check_usable(real, settings) if kind == "real" else []
    print(_data_summary(kind, real, e6_warnings), flush=True)

    if mlflow is not None:
        tracking_db = (output_dir / "mlruns.db").resolve()
        artifact_root = (output_dir / "mlruns").resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
        experiment_name = "SkyShield-E1-E9"
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(experiment_name, artifact_location=artifact_root.as_uri())
        mlflow.set_experiment(experiment_name)

    per_seed: dict[str, dict] = {}
    fusion_last, components_last, models_last, context_last = None, None, None, None
    for position, seed in enumerate(settings.seeds, start=1):
        print(f"[seed {seed}] building dataset ({position}/{len(settings.seeds)}) ...", flush=True)
        run_ctx = mlflow.start_run(run_name=f"seed_{seed}") if mlflow is not None else contextlib.nullcontext()
        with run_ctx:
            if mlflow is not None:
                mlflow.log_param("seed", seed)
                mlflow.log_param("dataset", kind)
            context = build_context(seed, settings, real)
            context_last = context

            core = run_e1_e2_e9(context)
            models = core.pop("_models")
            e3 = run_e3(context, models)
            e4_bundle = run_e4(context, models)
            fusion, components = e4_bundle.pop("_fusion"), e4_bundle.pop("_components")
            e5 = run_e5(context, models)
            e6 = run_e6(context)
            e7 = run_e7(context, models)
            e8 = run_e8(context, models, fusion)
            gnss = run_gnss(context)

            if mlflow is not None:
                for metric_name, val in (
                    ("e1_xgb_roc_auc", core["E1"]["xgboost"].get("roc_auc")),
                    ("e5_robust_acc", e5.get("hardened", {}).get("robust_accuracy") if isinstance(e5.get("hardened"), dict) else None),
                    ("e8_latency_ms", e8.get("per_update_latency_ms")),
                ):
                    if val is not None and np.isfinite(float(val)):
                        mlflow.log_metric(metric_name, float(val))
                serving_dir = config.DATA.models / "serving"
                if serving_dir.exists():
                    mlflow.log_artifacts(str(serving_dir), artifact_path="serving_models")

        per_seed[str(seed)] = {
            "E1": core["E1"], "E2": core["E2"], "E3": e3, "E4": e4_bundle["E4"],
            "E5": e5, "E6": e6, "E7": e7, "E8": e8, "E9": core["E9"],
            "gnss_loso": gnss,
            "dataset": {
                "adsb": kind,
                "rows": int(len(context.frame)),
                "aircraft": int(context.frame["icao24"].nunique()),
                "rows_by_provenance": {str(key): int(value) for key, value in
                                       context.frame[config.DATA_SOURCE_COLUMN].value_counts().items()},
                "windows": {name: int(len(dataset)) for name, dataset in context.datasets.items()},
                "attacked_test_windows": int(context.binary["test"].sum()),
            },
        }
        fusion_last, components_last, models_last = fusion, components, models

        def fmt(container: object, key: str) -> str:
            try:
                return f"{_safe(container, key):.3f}"
            except (KeyError, TypeError):
                return "n/a"

        print(
            f"[seed {seed}] E1 xgb recall {fmt(core['E1']['xgboost'], 'detection_rate')} | "
            f"E3 pgd recall {fmt(e3.get('pgd_eps0.1'), 'attacked_recall') if isinstance(e3.get('pgd_eps0.1'), dict) else 'n/a'} | "
            f"E8 latency {(e8.get('per_update_latency_ms') or float('nan')):.0f} ms",
            flush=True,
        )

    experiments = {
        experiment_id: _combine([per_seed[str(seed)][experiment_id] for seed in settings.seeds])
        for experiment_id in ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9")
    }
    e5_std_node = experiments["E5"].get("standard", {}).get("robust_accuracy", {})
    e5_hrd_node = experiments["E5"].get("hardened", {}).get("robust_accuracy", {})
    experiments["E5"]["significance"] = significance_test(
        a_scores=e5_std_node.get("per_seed", []) if isinstance(e5_std_node, dict) else [],
        b_scores=e5_hrd_node.get("per_seed", []) if isinstance(e5_hrd_node, dict) else [],
        label_a="standard_training",
        label_b="pgd_adversarial_training",
    )
    e4_ml_node = experiments["E4"].get("ml_only", {}).get("false_alarm_rate", {})
    e4_phys_node = experiments["E4"].get("fusion_with_physics", {}).get("false_alarm_rate", {})
    experiments["E4"]["significance"] = significance_test(
        a_scores=e4_ml_node.get("per_seed", []) if isinstance(e4_ml_node, dict) else [],
        b_scores=e4_phys_node.get("per_seed", []) if isinstance(e4_phys_node, dict) else [],
        label_a="ml_only",
        label_b="fusion_with_physics",
    )
    assert_coverage(experiments)

    first = per_seed[str(settings.seeds[0])]["dataset"]
    results = {
        "banner": config.SAFETY_BANNER,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds": list(settings.seeds),
        "settings": {
            "dataset": settings.dataset, "min_track_messages": settings.min_track_messages,
            "attack_messages": settings.attack_messages,
            "flights_per_cell": settings.flights_per_cell, "days": settings.days,
            "attacks_per_family": settings.attacks_per_family, "window_size": settings.window_size,
            "stride": settings.stride, "ae_epochs": settings.ae_epochs, "clf_epochs": settings.clf_epochs,
            "target_far": settings.target_far, "hardening_epsilon": settings.hardening_epsilon,
        },
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": SKLEARN_VERSION, "xgboost": XGBOOST_VERSION, "torch": TORCH_VERSION,
        },
        "dataset": {
            **first,
            "import": real.report(),
            # external label -> SkyShield family in force; None = left out of the import
            "label_map": {str(code): (family.value if family is not None else None)
                          for code, family in label_mapping(settings).items()},
            "e6_skipped": e6_warnings,
        },
        "fusion": fusion_last.weights() if fusion_last else None,
        "experiments": experiments,
        "per_seed": per_seed,
        "notes": {
            "E1": "Binary anomaly detection on the untouched test split; AE thresholded at the false-alarm budget on clean validation windows.",
            "E2": "Five-class family classification; ghosts are physically consistent and are the honest hard case.",
            "E3": "Evasion against the LSTM sequence classifier; epsilon in standardized L-inf units.",
            "E4": "Fused detector variants, each thresholded at its own false-alarm budget.",
            "E6": "Cross strategies reuse the in-domain scaler, as serving would.",
            "E7": "Label-flip poisoning of attacked training windows, capped by availability; actual rates reported.",
            "E8": "Full single-track update: kinematics + window + physics + ML + fusion, one process.",
            "fusion": "The logistic weights are data-driven. On the bootstrap data the cross-source weight can come out negative: injected ADS-B aircraft have no GNSS record (score 0) while GNSS-spoofed benign rows score ~1 with label 0, so the component is anti-correlated with the window label. Expect it to turn positive on real ADS-B/GNSS-paired attack data.",
            "data": (
                "Recorded flights come from the imported files (rows_by_provenance tells recorded from simulated); "
                "the four SkyShield families are simulated on them, and rows a dataset's authors injected keep "
                "their mapped family. Recorded flights have no GNSS twin: a simulated receiver (simulated_clean) "
                "gives the cross-source stream its reference."
                if kind == "real" else
                "Recorded-looking flights are the deterministic bootstrap sample (simulated_clean); every attack "
                "row is simulated by the attack simulator or the adversarial lab."
            ),
            "gnss": (
                "Leave-one-scenario-out per battery on imported TEXBAT/OAKBAT extracts; cross_battery applies a "
                "detector trained on one battery, with its own threshold, to the other."
                if context_last.gnss_batteries else
                "Scenarios simulated from clean records stand in for TEXBAT/OAKBAT; no feature tables were imported."
            ),
        },
    }
    metrics_path = output_dir / METRICS_FILE
    metrics_path.write_text(json.dumps(jsonable(results), indent=2), encoding="utf-8")

    plots = make_plots(experiments, output_dir) if settings.plots else []
    print(f"wrote {metrics_path}")
    for plot in plots:
        print(f"wrote {plot}")
    return results


def _data_summary(kind: str, real: datasets.RealData, e6_warnings: list[str]) -> str:
    """One line telling the operator which bytes the run is built on."""
    if kind == "real":
        report = real.adsb.report
        line = (f"[data] real ADS-B: {len(report['files'])} file(s), {report['recorded_rows']:,} recorded rows of "
                f"{report['recorded_aircraft']} aircraft, {report['injected_rows']:,} rows injected by the dataset"
                f"{f' ({report['injected_rows'] and ', '.join(f'{v} {k}' for k, v in report['injected_by_family'].items())})' if report['injected_rows'] else ''}")
        if report["left_out_rows"]:
            line += "; left out: " + ", ".join(f"{count} {reason}" for reason, count in report["left_out_rows"].items())
    else:
        line = "[data] bootstrap sample generated by scripts.generate_sample_data"
    if real.gnss:
        line += " | GNSS batteries: " + ", ".join(
            f"{name} ({len(records):,} records)" for name, records in sorted(real.gnss.items())
        )
    for warning in e6_warnings:
        line += f"\n[data] {warning}"
    return line


def _parse_label_map(values: list[str]) -> tuple[tuple[int, str | None], ...]:
    parsed = []
    for value in values:
        label, separator, family = value.partition("=")
        if not separator or not label.strip().isdigit() or not family.strip():
            raise argparse.ArgumentTypeError(f"--label-map expects LABEL=FAMILY (for example 3=drift), got {value!r}")
        family = family.strip().lower()
        parsed.append((int(label), None if family in ("none", "excluded") else family))
    return tuple(parsed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run experiments E1-E9 over multiple seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(RunSettings.seeds))
    parser.add_argument("--flights-per-cell", type=int, default=RunSettings.flights_per_cell)
    parser.add_argument("--days", type=int, default=RunSettings.days)
    parser.add_argument("--attacks-per-family", type=int, default=RunSettings.attacks_per_family)
    parser.add_argument("--min-track-messages", type=int, default=RunSettings.min_track_messages,
                        help="aircraft below this many messages are not attacked (lower it for short real tracks)")
    parser.add_argument("--attack-messages", type=int, default=RunSettings.attack_messages,
                        help="upper bound on the messages per simulated attack")
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default=RunSettings.dataset,
                        help="real ADS-B files under the raw directory when present (auto), always (real) or never (bootstrap)")
    parser.add_argument("--raw-dir", default=None, help=f"directory holding opensky/, mendeley/, texbat/, oakbat/ "
                                                        f"(default: {config.DATA.raw})")
    parser.add_argument("--label-map", action="append", default=[], metavar="LABEL=FAMILY",
                        help="map an external attack label to a SkyShield family (or 'excluded'); repeatable")
    parser.add_argument("--output", default=None, help=f"output directory (default: {config.DATA.artifacts})")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    settings = RunSettings(
        seeds=tuple(args.seeds), flights_per_cell=args.flights_per_cell, days=args.days,
        attacks_per_family=args.attacks_per_family,
        min_track_messages=args.min_track_messages, attack_messages=args.attack_messages,
        dataset=args.dataset, raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        label_map=_parse_label_map(args.label_map),
        output_dir=Path(args.output) if args.output else None, plots=not args.no_plots,
    )
    run(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
