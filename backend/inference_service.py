"""Serving-time inference: every model loaded once, one call per track update.

The service bundles what a single-track update needs: the feature scaler, the
XGBoost anomaly detector, the hardened LSTM sequence classifier (family
attribution), the physics rule engine, the calibrated fusion layer and a SHAP
TreeExplainer built once at startup.

``load`` reads a previously bootstrapped artifact set; ``bootstrap`` trains one
deterministically from the sample generator so the backend runs out of the
box. The per-update budget is ``config.MAX_PER_UPDATE_LATENCY_S``; every
verdict carries its measured latency, and :func:`InferenceService.verify_latency`
asserts the budget over a sample of updates.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from backend.models import severity_for_risk, utc_now_iso
from ml_pipeline import (
    adversarial_lab,
    attack_simulator,
    config,
    explainability,
    features,
    fusion as fusion_module,
    gnss_module,
    ingestion,
    physics,
    splits,
)
from ml_pipeline.models import BaseDetector, DETECTOR_REGISTRY, baselines, sequence_model
from scripts import generate_sample_data as generator

XGB_FILE = "xgb_binary.joblib"
SCALER_FILE = "feature_scaler.joblib"
CLASSIFIER_FILE = "sequence_classifier.pt"
FUSION_FILE = "fusion.joblib"
MANIFEST_FILE = "manifest.json"

FAMILY_NAMES = {int(label): config.TrackLabel(label).name.lower() for label in config.TrackLabel}


@dataclass(frozen=True)
class TrackVerdict:
    """The result of one track update."""

    icao24: str
    timestamp: str
    risk_score: float
    confidence: float
    severity: str
    is_alert: bool
    attack_type: str
    """Best family guess from the sequence classifier; empty when clean."""
    family_confidence: float
    ml_score: float
    physics_risk: float
    physics_rules: tuple[str, ...]
    latency_ms: float
    cross_source_score: float = 0.0
    """Always 0 during replay: the console shows it as an unfused stream."""
    banner: str = config.SAFETY_BANNER

    def components(self) -> dict[str, float]:
        """The three evidence streams behind the fused risk, in 0-1."""
        return {"ml_anomaly": self.ml_score, "physics": self.physics_risk, "cross_source": self.cross_source_score}


class InferenceService:
    """All detectors of one SkyShield process, loaded once."""

    def __init__(self, scaler, xgb, classifier, fusion, explainer, meta: dict, models_dir: Path | None = None):
        self.scaler = scaler
        self.xgb = xgb
        self.classifier = classifier
        self.fusion = fusion
        self._explainer = explainer  # built once; explainability.explain_tabular would rebuild per call
        self.meta = meta
        self.models_dir = models_dir

    # -- construction ------------------------------------------------------

    @classmethod
    def prepare(cls, models_dir: Path | str | None = None) -> InferenceService:
        """The serving set, trained first when there is none yet.

        What the server does on its first start, done ahead of time by
        ``scripts.run_all.py bootstrap``, so that the start is quick and a
        container does not have to write to its data mount. ``models_dir``
        defaults to the serving location under ``data/models``.
        """
        directory = Path(models_dir) if models_dir is not None else config.DATA.models / "serving"
        try:
            return cls.load(directory)
        except FileNotFoundError:
            print(f"no serving models under {directory}: training them now (about half a minute) ...", flush=True)
            return cls.bootstrap(directory)

    @classmethod
    def load(cls, models_dir: Path | str) -> InferenceService:
        """Load a bootstrapped artifact set; raises when the directory is empty."""
        import shap

        directory = Path(models_dir)
        manifest_path = directory / MANIFEST_FILE
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"no serving models under {directory}; call InferenceService.bootstrap first "
                "or start the server, which bootstraps on first run"
            )
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        classifier, classifier_meta = sequence_model.load_checkpoint(directory / CLASSIFIER_FILE)
        detector_key = str(meta.get("served_detector", baselines.XGBOOST))
        detector_cls = DETECTOR_REGISTRY.get(detector_key)
        if detector_cls is None:
            raise ValueError(f"unknown served_detector {detector_key!r}; registered: {sorted(DETECTOR_REGISTRY)}")
        detector_path = directory / str(meta.get("served_detector_file", XGB_FILE))
        detector = detector_cls.load(detector_path)
        if not isinstance(detector, BaseDetector):
            raise TypeError(f"loaded detector {detector_key!r} does not satisfy BaseDetector")
        service = cls(
            scaler=features.FeatureScaler.load(directory / SCALER_FILE),
            xgb=detector,
            classifier=classifier,
            fusion=fusion_module.FusionModel.load(directory / FUSION_FILE),
            explainer=None,
            meta={**meta, "classifier": classifier_meta},
            models_dir=directory,
        )
        service._explainer = shap.TreeExplainer(service.xgb.estimator) if hasattr(service.xgb, "estimator") else None
        return service

    @classmethod
    def bootstrap(
        cls,
        models_dir: Path | str,
        *,
        seed: int = config.DEFAULT_SEED,
        flights_per_cell: int = 2,
        days: int = 3,
        attacks_per_family: int = 3,
        min_track_messages: int = 280,
        clf_epochs: int = 6,
        hardening_epsilon: float = adversarial_lab.HARDENING_EPSILON,
    ) -> InferenceService:
        """Train a deterministic serving set from the sample generator and save it.

        The defaults use a larger sample than the unit-test fixtures: a serving
        detector trained on the tiny configuration barely recognizes drift
        (held-out recall ~0.25), while this size reaches the Phase 3 smoke
        level (~0.6 recall at ~0 false alarms). Which seed ends up used
        depends on the splits: the calibration split needs attacked windows to
        calibrate the fusion layer, and on a small dataset that is seed luck.
        The first candidate seed whose validation split carries attacked
        windows wins, deterministically.
        """
        candidates = tuple(dict.fromkeys((seed, 7, 123, 2024, 31415)))
        attempts = []
        for candidate in candidates:
            try:
                return cls._bootstrap_once(
                    models_dir, seed=candidate, flights_per_cell=flights_per_cell, days=days,
                    attacks_per_family=attacks_per_family, min_track_messages=min_track_messages,
                    clf_epochs=clf_epochs, hardening_epsilon=hardening_epsilon,
                )
            except ValueError as error:
                attempts.append(f"seed {candidate}: {error}")
        raise ValueError("no candidate seed produced a usable split: " + "; ".join(attempts))

    @classmethod
    def _bootstrap_once(
        cls,
        models_dir: Path | str,
        *,
        seed: int,
        flights_per_cell: int,
        days: int,
        attacks_per_family: int,
        min_track_messages: int,
        clf_epochs: int,
        hardening_epsilon: float,
    ) -> InferenceService:
        import shap

        directory = Path(models_dir)
        directory.mkdir(parents=True, exist_ok=True)
        config.set_global_seeds(seed)

        sample = generator.generate(generator.GeneratorConfig(seed=seed, flights_per_cell=flights_per_cell, days=days))
        clean = ingestion.ingest(sample.adsb).frame
        attacked = attack_simulator.simulate(
            clean,
            attack_simulator.AttackSettings(
                seed=seed, attacks_per_family=attacks_per_family, min_track_messages=min_track_messages
            ),
        )
        frame = ingestion.ingest(attacked.frame).frame
        scratch = directory / f".bootstrap-{seed}"
        flight_dir = scratch / config.SplitStrategy.FLIGHT.value
        splits.write_splits(frame, flight_dir, config.SplitStrategy.FLIGHT, seed=seed)
        parts = splits.load_splits(flight_dir)
        datasets = {name: features.build_windows(part) for name, part in parts.items()}
        scaler = features.FeatureScaler.fit(datasets["train"])
        scaled = {name: scaler.transform_tabular(dataset.tabular) for name, dataset in datasets.items()}
        sequences = {name: scaler.transform_sequence(dataset.sequences) for name, dataset in datasets.items()}
        labels = {name: dataset.tabular["label"].to_numpy() for name, dataset in datasets.items()}
        binary = {name: baselines.binary_targets(labels[name]) for name in datasets}
        if not binary["val"].any():
            raise ValueError("validation split carries no attacked windows; fusion cannot be calibrated")

        train_features = pd.DataFrame(scaled["train"], columns=list(features.WINDOW_FEATURES))
        xgb = baselines.train_baseline(baselines.XGBOOST, baselines.BINARY_TASK, train_features, binary["train"], seed=seed)
        bounds = adversarial_lab.FeatureBounds.from_clean(sequences["train"][labels["train"] == 0])
        classifier, _, wall_time = adversarial_lab.adversarial_training(
            sequences["train"], labels["train"], hardening_epsilon, bounds,
            epochs=clf_epochs, learning_rate=2e-3, seed=seed,
        )

        gnss = gnss_module.simulate_spoofing(sample.gnss, gnss_module.SpoofingSettings(seed=seed))
        consistency = gnss_module.cross_source_consistency(frame, gnss.frame)
        components = {
            name: fusion_module.make_components(
                xgb.probabilities(scaled[name])[:, 1],
                physics.assess_windows(dataset.tabular)["physics_risk"].to_numpy(),
                fusion_module.cross_source_window_scores(dataset.tabular, consistency, features.WindowConfig().window_size),
            )
            for name, dataset in datasets.items()
        }
        fusion = fusion_module.FusionModel.fit(
            components["train"], binary["train"], components["val"], binary["val"],
            method=fusion_module.ISOTONIC, target_far=config.TARGET_FALSE_ALARM_RATE,
        )

        scaler.save(directory / SCALER_FILE)
        baselines.save_baseline(xgb, directory / XGB_FILE)
        sequence_model.save_checkpoint(
            directory / CLASSIFIER_FILE, classifier,
            sequence_model.clean_for_checkpoint({"kind": "hardened", "epochs": clf_epochs, "seed": seed,
                                                 "epsilon": hardening_epsilon, "wall_time_s": wall_time}),
        )
        fusion.save(directory / FUSION_FILE)
        metrics = baselines.detection_metrics(binary["test"], xgb.probabilities(scaled["test"])[:, 1])
        manifest = {
            "banner": config.SAFETY_BANNER,
            "served_detector": baselines.XGBOOST,
            "served_detector_file": XGB_FILE,
            "bootstrap": {
                "seed": seed, "flights_per_cell": flights_per_cell, "days": days,
                "attacks_per_family": attacks_per_family, "clf_epochs": clf_epochs,
                "hardening_epsilon": hardening_epsilon,
            },
            "held_out_detection": {key: metrics[key] for key in ("precision", "recall", "false_alarm_rate", "roc_auc")},
            "fusion_threshold": fusion.threshold,
            "fusion_weights": fusion.weights(),
            "created_utc": utc_now_iso(),
        }
        (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        service = cls(scaler=scaler, xgb=xgb, classifier=classifier, fusion=fusion, explainer=None,
                      meta=manifest, models_dir=directory)
        service._explainer = shap.TreeExplainer(xgb.estimator)
        return service

    # -- inference ---------------------------------------------------------

    def update(self, track: pd.DataFrame) -> TrackVerdict | None:
        """One track update: features, physics, ML, fusion — measured.

        ``track`` is the aircraft's messages received so far (the replay
        engine's growing prefix). Returns None while the track is too short
        for one window.
        """
        started = time.perf_counter()
        dataset = features.build_windows(track, features.WindowConfig())
        if len(dataset.tabular) == 0:
            return None
        row = dataset.tabular.tail(1)
        sequence = dataset.sequences[-1:]

        physics_row = physics.assess_windows(row).iloc[0]
        ml_score = float(self.xgb.predict_proba(self.scaler.transform_tabular(row))[0])
        components = fusion_module.make_components(
            [ml_score], [float(physics_row["physics_risk"])], [0.0],  # no GNSS stream in replay
        )
        risk = float(self.fusion.risk(components)[0])
        probability = float(self.fusion.probabilities(components)[0])
        confidence = float(self.fusion.confidence(components)[0])
        is_alert = bool(probability >= self.fusion.threshold)

        family, family_confidence = "", 0.0
        if is_alert:
            probabilities = sequence_model.classifier_probabilities(self.classifier, self.scaler.transform_sequence(sequence))[0]
            winner = int(np.argmax(probabilities))
            family_confidence = float(probabilities[winner])
            family = FAMILY_NAMES.get(winner, "") if winner > 0 else ""

        return TrackVerdict(
            icao24=str(row["icao24"].iloc[0]),
            timestamp=row["timestamp"].iloc[0].isoformat(),
            risk_score=risk,
            confidence=confidence,
            severity=severity_for_risk(risk),
            is_alert=is_alert,
            attack_type=family,
            family_confidence=family_confidence,
            ml_score=ml_score,
            physics_risk=float(physics_row["physics_risk"]),
            physics_rules=tuple(rule for rule in str(physics_row["physics_rules"]).split(",") if rule),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def explain(self, track: pd.DataFrame) -> list[dict]:
        """Top SHAP drivers of the latest window, through the cached explainer."""
        dataset = features.build_windows(track, features.WindowConfig())
        if len(dataset.tabular) == 0:
            return []
        row = dataset.tabular.tail(1)
        return self.explain_window(row)

    def explain_window(self, row: pd.DataFrame) -> list[dict]:
        """Top SHAP drivers of one already-built window row."""
        if self._explainer is None or not hasattr(self.xgb, "feature_names"):
            return []
        matrix = row[list(self.xgb.feature_names)].to_numpy(dtype="float64")
        values = np.asarray(self._explainer.shap_values(matrix))
        if values.ndim == 3:  # binary forests return (rows, features, classes)
            values = values[:, :, -1]
        return explainability._ranked(np.asarray(self.xgb.feature_names), values[0], explainability.TOP_K)

    def timeline(self, track: pd.DataFrame, every: int = 5) -> pd.DataFrame:
        """Per-window verdicts over a whole track, for the inspector's charts.

        Runs the same physics, ML and fusion calls as :meth:`update` on every
        ``every``-th window so the plotted risk curve is the served curve.
        """
        dataset = features.build_windows(track, features.WindowConfig())
        if len(dataset.tabular) == 0:
            return pd.DataFrame()
        tabular = dataset.tabular.iloc[::every]
        physics_rows = physics.assess_windows(tabular)
        ml_scores = self.xgb.predict_proba(self.scaler.transform_tabular(tabular))
        components = fusion_module.make_components(
            ml_scores, physics_rows["physics_risk"].to_numpy(), np.zeros(len(tabular))
        )
        probabilities = self.fusion.probabilities(components)
        return pd.DataFrame({
            "timestamp": tabular["timestamp"].astype("str"),
            "altitude": tabular["altitude_mean"].to_numpy(),
            "velocity": tabular["speed_mps_mean"].to_numpy(),
            "risk_score": self.fusion.risk(components),
            "confidence": self.fusion.confidence(components),
            "ml_score": ml_scores,
            "physics_risk": physics_rows["physics_risk"].to_numpy(),
            "is_alert": probabilities >= self.fusion.threshold,
            "physics_rules": physics_rows["physics_rules"].to_numpy(),
        })

    def verify_latency(self, tracks: dict[str, pd.DataFrame], updates: int = 8) -> dict:
        """Assert the per-update budget over a sample of full updates."""
        latencies = []
        for track in list(tracks.values())[:3]:
            prefix = track.head(features.WindowConfig().window_size + 40)
            for cut in range(features.WindowConfig().window_size, len(prefix), max(len(prefix) // updates, 1)):
                verdict = self.update(track.iloc[:cut])
                if verdict is not None:
                    latencies.append(verdict.latency_ms)
        if not latencies:
            raise ValueError("no verdict could be computed from the given tracks")
        worst = max(latencies)
        if worst >= config.MAX_PER_UPDATE_LATENCY_S * 1000.0:
            raise RuntimeError(f"per-update latency {worst:.0f} ms exceeds the {config.MAX_PER_UPDATE_LATENCY_S:.0f} s budget")
        return {"updates": len(latencies), "mean_ms": float(np.mean(latencies)), "max_ms": worst,
                "budget_ms": config.MAX_PER_UPDATE_LATENCY_S * 1000.0}
