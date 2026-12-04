"""Layer 5 - the experiment harness E1-E9 and the latency budget.

Covers F10 (reproducible export) and the research questions RQ1-RQ5 through
the experiments that answer them. The session fixtures run the real harness
twice in its fast configuration (one seed, few epochs): once on the bootstrap
sample and once on imported stand-in files.
"""

from __future__ import annotations

import argparse
import gc
import math
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from backend.replay_manager import default_tracks
from ml_pipeline import config, datasets, ingestion
from pathlib import Path
from scripts import generate_sample_data as generator, run_experiments as rx
from tests.helpers import write_opensky

BUDGET_MS = config.MAX_PER_UPDATE_LATENCY_S * 1000.0
SHARE_METRICS = ("recall", "precision", "f1", "rate", "auc", "accuracy", "agreement", "success")


def is_aggregate(value) -> bool:
    return isinstance(value, dict) and "mean" in value and "per_seed" in value


def aggregates(node, key: str) -> list[dict]:
    """Every ``{mean, std, per_seed}`` of metric ``key`` anywhere below ``node``.

    A metric is one aggregate, or one per class (E2), or one per detector and strategy.
    """
    found = []
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                if is_aggregate(value):
                    found.append(value)
                elif isinstance(value, dict):
                    found.extend(item for item in value.values() if is_aggregate(item))
                elif isinstance(value, list):
                    found.extend(item for item in value if is_aggregate(item))
            found.extend(aggregates(value, key))
    elif isinstance(node, list):
        for item in node:
            found.extend(aggregates(item, key))
    return found


def numeric(node) -> list[float]:
    """The finite numbers among a node's leaves."""
    if isinstance(node, bool) or node is None:
        return []
    if isinstance(node, (int, float)):
        return [float(node)] if math.isfinite(node) else []
    if isinstance(node, dict):
        return [value for item in node.values() for value in numeric(item)]
    if isinstance(node, list):
        return [value for item in node for value in numeric(item)]
    return []


# ---------------------------------------------------------------------------
# The harness on the bootstrap sample
# ---------------------------------------------------------------------------


def test_artifacts_directory_is_part_of_the_layout(tmp_path):
    layout = config.DataLayout.under(tmp_path)
    assert layout.artifacts == tmp_path / "artifacts"
    layout.create()
    assert layout.artifacts.is_dir()


def test_harness_exports_every_experiment(export):
    file, results, exported = export.file, export.results, export.exported

    assert file.is_file() and file.name == rx.METRICS_FILE
    assert exported["banner"] == config.SAFETY_BANNER
    assert exported["seeds"] == [export.settings.seeds[0]]
    assert set(exported["experiments"]) == {experiment.id for experiment in config.EXPERIMENTS.values()}

    text = file.read_text(encoding="utf-8")
    for experiment in config.EXPERIMENTS.values():
        missing = [metric for metric in experiment.metrics if f'"{metric}"' not in text]
        assert not missing, (experiment.id, missing)

    for plot in (
        "e1_baseline_comparison.png", "e2_confusion_matrix.png", "e3_evasion_curves.png",
        "e5_adversarial_training.png", "e6_generalization.png", "e7_poisoning.png", "e8_latency.png",
    ):
        assert (export.directory / plot).stat().st_size > 10_000, plot

    latency = results["experiments"]["E8"]["per_update_latency_ms"]["mean"]
    assert 0 < latency < BUDGET_MS

    # the aggregated shape carries mean/std/per_seed for numeric leaves
    recall = results["experiments"]["E1"]["xgboost"]["detection_rate"]
    assert set(recall) == {"mean", "std", "per_seed"} and len(recall["per_seed"]) == 1
    assert "lightgbm" in results["experiments"]["E1"]
    assert "lightgbm" in results["experiments"]["E2"]
    for exp_id in ("E4", "E5"):
        sig = results["experiments"][exp_id]["significance"]
        assert {"p_value", "significant", "n_seeds", "caveat"} <= set(sig)


def test_every_experiment_holds_valid_numbers_for_every_required_metric(export):
    """E1-E9 each export at least one finite value for every metric the PRD names, within its range."""
    experiments = export.exported["experiments"]
    seeds = len(export.exported["seeds"])

    for experiment in config.EXPERIMENTS.values():
        node = experiments[experiment.id]
        for metric in experiment.metrics:
            entries = aggregates(node, metric)
            assert entries, (experiment.id, metric)
            for entry in entries:
                assert {"mean", "per_seed"} <= set(entry) and len(entry["per_seed"]) == seeds, (experiment.id, metric)
                assert not isinstance(entry["mean"], (int, float)) or "std" in entry, (experiment.id, metric)
            # defined on at least one seed (a class no test split holds is legitimately undefined)
            assert any(numeric(entry["per_seed"]) for entry in entries), (experiment.id, metric)
            for value in numeric([entry["mean"] for entry in entries]):
                if metric.endswith("_drop"):
                    assert -1.0 <= value <= 1.0, (experiment.id, metric, value)  # a held-out split may do better
                    continue
                assert value >= 0.0, (experiment.id, metric, value)
                if any(tag in metric for tag in SHARE_METRICS):
                    assert value <= 1.0, (experiment.id, metric, value)
                if metric == "per_update_latency_ms":
                    assert value < BUDGET_MS, (experiment.id, metric, value)


def test_the_research_questions_are_answered_by_their_experiments(export):
    """RQ1-RQ5 map onto E3-E7, and each of those carries its primary metric."""
    experiments = export.exported["experiments"]
    answering = {experiment.research_question: experiment for experiment in config.EXPERIMENTS.values()
                 if experiment.research_question}
    assert set(answering) == {"RQ1", "RQ2", "RQ3", "RQ4", "RQ5"}
    for question, experiment in answering.items():
        for metric in experiment.metrics:
            entries = [entry for entry in aggregates(experiments[experiment.id], metric) if numeric(entry["per_seed"])]
            assert entries, (question, experiment.id, metric)


def test_a_contexts_scratch_directory_lives_no_longer_than_the_context():
    """Every harness run used to leave its per-seed split directory behind in the temp folder."""
    context = rx.build_context(config.DEFAULT_SEED, rx.RunSettings(flights_per_cell=1, days=3, attacks_per_family=2))
    scratch = context.scratch
    assert scratch.is_dir() and list(scratch.rglob("*.parquet"))  # the splits are there while the context lives

    del context
    gc.collect()

    assert not scratch.exists()


def test_the_per_class_metrics_keep_one_schema_whatever_the_splits_hold(export):
    """E2's per-class recall aggregates into one entry per class, with a fixed set of classes.

    The aggregation used to depend on the data: when every seed's test split held the same
    families the per-seed dicts were merged class by class, otherwise the list was kept as
    was, and a single-seed run produced a shape the Robustness Lab could not read.
    """
    e2 = export.exported["experiments"]["E2"]
    classes = {"0", *(str(label.value) for label in config.TrackLabel if label != config.TrackLabel.CLEAN)}
    for detector in ("random_forest", "xgboost", "lightgbm", "lstm_classifier"):
        for metric in ("per_class_recall", "per_class_support"):
            node = e2[detector][metric]
            assert set(node) == classes, (detector, metric, sorted(node))
            for entry in node.values():
                assert set(entry) == {"mean", "std", "per_seed"} and len(entry["per_seed"]) == 1


# ---------------------------------------------------------------------------
# The harness on imported files
# ---------------------------------------------------------------------------


SEED = 42
REPO = Path(__file__).resolve().parents[1]
REAL = config.DataSource.REAL_RECORDED.value
ATTACK = config.DataSource.SIMULATED_ATTACK.value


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


def test_the_harness_runs_on_imported_files_and_records_their_provenance(real_export):
    tmp_path, results, exported = real_export.directory, real_export.results, real_export.exported

    assert (tmp_path / rx.METRICS_FILE).is_file()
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
    assert 0 < exported["experiments"]["E8"]["per_update_latency_ms"]["mean"] < BUDGET_MS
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
# Latency budget (E8)
# ---------------------------------------------------------------------------


def test_latency_of_a_full_update(service):
    tracks = default_tracks()
    report = service.verify_latency(tracks, updates=6)
    assert report["max_ms"] < BUDGET_MS
    assert report["updates"] >= 3


def _growing_prefixes() -> Iterator[pd.DataFrame]:
    """Full single-track updates: every prefix length of the first tracks of the sample."""
    window = 30
    for track in list(default_tracks().values())[:3]:
        track = track.sort_values("timestamp", kind="stable").reset_index(drop=True)
        for cut in range(window + 20, min(len(track), window + 200) + 1, 15):
            yield track.iloc[:cut]


def test_median_single_track_inference_is_under_one_second(service):
    """E8's gate: features + physics + ML + fusion of one track update, median strictly below 1 s."""
    latencies = [verdict.latency_ms for prefix in _growing_prefixes()
                 if (verdict := service.update(prefix)) is not None]

    assert len(latencies) >= 20
    median = float(np.median(latencies))
    assert 0 < median < BUDGET_MS, latencies
    assert float(np.percentile(latencies, 95)) < BUDGET_MS, latencies
