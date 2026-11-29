"""Fixtures shared by every test module.

One small world, built once per session and kept out of ``data/``:

- a tiny generated sample (15 flights over 3 days) and what is derived from
  it: an attacked frame, splits, window features, trained detectors and a
  serving set;
- two experiment exports from the harness in its fast configuration (bootstrap
  data, and imported stand-in files);
- the application ``uvicorn backend.main:app`` serves, console included.

Every test starts from the same seeds and gets its own SQLite alert store, so
the suite is deterministic and never touches a production file.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from types import SimpleNamespace

# Redirect the data directory *before* ``ml_pipeline.config`` is imported anywhere:
# models, exports and alert stores written by the suite land in a temporary
# directory that is removed when the session ends.
_TEST_ROOT = Path(tempfile.mkdtemp(prefix="skyshield-tests-"))
atexit.register(shutil.rmtree, _TEST_ROOT, ignore_errors=True)
os.environ["SKYSHIELD_DATA_DIR"] = str(_TEST_ROOT / "data")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from nicegui import background_tasks, core  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from httpx2 import ASGITransport, AsyncClient  # noqa: E402
from nicegui.testing import User  # noqa: E402

import backend.main  # noqa: E402,F401  importing the application module is what mounts the console
from backend import database  # noqa: E402
from backend.inference_service import InferenceService  # noqa: E402
from backend.main import create_app  # noqa: E402
from ml_pipeline import attack_simulator, config, features, fusion as fusion_module, gnss_module, ingestion, physics, splits  # noqa: E402
from ml_pipeline.models import baselines, sequence_model  # noqa: E402
from scripts import generate_sample_data as generator  # noqa: E402
from scripts import run_experiments as rx  # noqa: E402

SEED = config.DEFAULT_SEED
MODEL_SEED = 7  # the seed the detector fixtures are trained with
HARNESS_SEED = 7
PRODUCTION_DATA = config.PROJECT_ROOT / "data"
SPLIT_NAMES = [split.value for split in config.Split]


def _harness(**overrides) -> rx.RunSettings:
    """The harness in its fast configuration: small data, few epochs, one seed."""
    settings = {"flights_per_cell": 1, "days": 3, "attacks_per_family": 2,
                "ae_epochs": 2, "clf_epochs": 6, "loso_trees": 40, "latency_updates": 8, **overrides}
    return rx.RunSettings(**settings)


# ---------------------------------------------------------------------------
# Session-wide guarantees
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _production_data_untouched() -> Generator[None, None, None]:
    """Fail the session if a test wrote into the repository's ``data/`` directory."""
    def snapshot() -> dict[str, tuple[int, int]]:
        if not PRODUCTION_DATA.is_dir():
            return {}
        return {path.relative_to(PRODUCTION_DATA).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
                for path in PRODUCTION_DATA.rglob("*") if path.is_file()}

    before = snapshot()
    config.DATA.create()
    yield
    after = snapshot()
    changed = sorted(before.keys() ^ after.keys()) + sorted(
        name for name in before.keys() & after.keys() if before[name] != after[name])
    if changed:
        raise pytest.UsageError(f"the test suite modified the repository's data/ directory: {changed[:10]}")


@pytest.fixture(autouse=True)
def _fixed_seeds() -> None:
    """Every test starts from the same random state, whatever ran before it."""
    config.set_global_seeds(SEED)


@pytest.fixture(autouse=True)
def _released_alert_store() -> Generator[None, None, None]:
    """No SQLite binding outlives the test that created it."""
    yield
    database.reset()


@pytest.fixture(autouse=True)
def _nicegui_tasks_do_not_outlive_their_test() -> Generator[None, None, None]:
    """A page built in-process (no request, no socket) arms timers that NiceGUI defers until an
    application starts. They must never run inside a later test's application: the deferred
    awaitables are closed and the startup handlers registered for them are dropped again."""
    startup_handlers = core.app._startup_handlers  # noqa: SLF001  (no public accessor; NiceGUI's own reset leaves them)
    armed = len(startup_handlers)
    yield
    background_tasks.reset()
    del startup_handlers[armed:]


# ---------------------------------------------------------------------------
# Small datasets, built once per session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def small_sample() -> SimpleNamespace:
    """The smallest generated sample (15 flights over 3 days): as generated and after ingestion."""
    generated = generator.generate(generator.GeneratorConfig(seed=SEED, flights_per_cell=1, days=3))
    return SimpleNamespace(generated=generated, clean=ingestion.ingest(generated.adsb).frame)


@pytest.fixture(scope="session")
def sample(small_sample) -> tuple:
    """``(generated, clean)``: the sample behind the stand-in real-data files."""
    return small_sample.generated, small_sample.clean


@pytest.fixture(scope="session")
def clean_sample(tmp_path_factory) -> pd.DataFrame:
    """A generated sample after a full Parquet round trip through ingestion (no corrupt or duplicate rows)."""
    from tests.helpers import small_settings

    directory = tmp_path_factory.mktemp("sample") / "raw"
    generator.write(generator.generate(small_settings()), directory)
    return ingestion.ingest(directory / generator.ADSB_FILE).frame


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory, sample) -> Path:
    """A ``data/raw`` with a stand-in for every real source."""
    from tests.helpers import write_gnss_battery, write_mendeley, write_opensky

    generated, clean = sample
    root = tmp_path_factory.mktemp("raw")
    write_opensky(root, clean)
    write_mendeley(root, clean["icao24"].iloc[0], clean)
    write_gnss_battery(root, "texbat", generated.gnss)
    write_gnss_battery(root, "oakbat", generated.gnss)
    return root


# ---------------------------------------------------------------------------
# Detectors, trained once per session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def phase2(tmp_path_factory, sample) -> SimpleNamespace:
    """The attacked sample with its splits, windows, scaler and GNSS detector."""
    generated, clean_frame = sample
    root = tmp_path_factory.mktemp("phase2")
    settings = attack_simulator.AttackSettings(seed=MODEL_SEED, attacks_per_family=2, min_track_messages=280)
    attacks = attack_simulator.simulate(clean_frame, settings)
    result = ingestion.ingest(attacks.frame)

    clean_path = root / "adsb_attacked.parquet"
    ingestion.write_parquet(result.frame, clean_path)
    split_dir = root / "splits"
    split_manifest = splits.write_splits(result.frame, split_dir, config.SplitStrategy.FLIGHT)
    parts = splits.load_splits(split_dir)

    window = features.WindowConfig()
    windows = {name: features.build_windows(parts[name], window) for name in SPLIT_NAMES}
    scaler = features.FeatureScaler.fit(windows["train"])
    scaled_tabular = {name: scaler.transform_tabular(windows[name].tabular) for name in SPLIT_NAMES}
    scaled_sequences = {name: scaler.transform_sequence(windows[name].sequences) for name in SPLIT_NAMES}

    gnss = gnss_module.simulate_spoofing(generated.gnss)
    loso = gnss_module.train_spoofing_detector(gnss.frame, seed=MODEL_SEED, n_estimators=150)
    consistency = gnss_module.cross_source_consistency(result.frame, gnss.frame)

    return SimpleNamespace(
        root=root, sample=generated, settings=settings, attacks=attacks, clean_frame=clean_frame,
        result=result, frame=result.frame, split_manifest=split_manifest, datasets=windows,
        scaler=scaler, scaled_tabular=scaled_tabular, scaled_sequences=scaled_sequences,
        gnss=gnss, loso=loso, consistency=consistency,
    )


@pytest.fixture(scope="session")
def sequence_detectors(phase2) -> SimpleNamespace:
    """Both sequence detectors, trained once for the whole session."""
    train_labels = phase2.datasets["train"].tabular["label"].to_numpy()
    autoencoder, ae_history = sequence_model.train_autoencoder(
        phase2.scaled_sequences["train"][train_labels == 0], epochs=5, seed=MODEL_SEED)
    classifier, clf_history = sequence_model.train_classifier(
        phase2.scaled_sequences["train"], train_labels, epochs=20, learning_rate=2e-3, seed=MODEL_SEED)
    return SimpleNamespace(autoencoder=autoencoder, ae_history=ae_history,
                           classifier=classifier, clf_history=clf_history)


@pytest.fixture(scope="session")
def phase3() -> dict:
    """One harness context with a detector, a fusion layer and their evidence streams."""
    context = rx.build_context(MODEL_SEED, _harness())
    train_features = pd.DataFrame(context.scaled["train"], columns=list(features.WINDOW_FEATURES))
    xgb = baselines.train_baseline(
        baselines.XGBOOST, baselines.BINARY_TASK, train_features, context.binary["train"], seed=MODEL_SEED)
    clf, _ = sequence_model.train_classifier(
        context.sequences["train"], context.labels["train"], epochs=4, learning_rate=2e-3, seed=MODEL_SEED)

    probability = {name: xgb.probabilities(context.scaled[name])[:, 1] for name in ("train", "val", "test")}
    physics_risk = {name: physics.assess_windows(dataset.tabular)["physics_risk"].to_numpy()
                    for name, dataset in context.datasets.items()}
    cross = {name: fusion_module.cross_source_window_scores(dataset.tabular, context.consistency, context.window.window_size)
             for name, dataset in context.datasets.items()}
    components = {name: fusion_module.make_components(probability[name], physics_risk[name], cross[name])
                  for name in ("train", "val", "test")}
    fusion = fusion_module.FusionModel.fit(
        components["train"], context.binary["train"], components["val"], context.binary["val"],
        method=fusion_module.ISOTONIC, target_far=config.TARGET_FALSE_ALARM_RATE)

    return {
        "context": context, "xgb": xgb, "clf": clf, "components": components, "fusion": fusion,
        "attacked_test": np.flatnonzero(context.binary["test"] == 1),
        "attacked_sequences": context.sequences["test"][context.binary["test"] == 1],
    }


@pytest.fixture(scope="session")
def service(tmp_path_factory) -> InferenceService:
    """A small serving model set, bootstrapped once for the whole run."""
    models_dir = tmp_path_factory.mktemp("serving")
    return InferenceService.bootstrap(models_dir, seed=SEED, clf_epochs=4)


# ---------------------------------------------------------------------------
# Experiment exports, produced once per session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def export(tmp_path_factory) -> SimpleNamespace:
    """One harness run in its fast configuration, on the bootstrap sample."""
    directory = tmp_path_factory.mktemp("export")
    settings = _harness(seeds=(HARNESS_SEED,), output_dir=directory, plots=True)
    results = rx.run(settings)
    file = directory / rx.METRICS_FILE
    return SimpleNamespace(settings=settings, results=results, directory=directory, file=file,
                           exported=json.loads(file.read_text(encoding="utf-8")))


@pytest.fixture(scope="session")
def real_export(tmp_path_factory, raw_dir) -> SimpleNamespace:
    """The same run on the imported stand-in files instead of the bootstrap sample."""
    directory = tmp_path_factory.mktemp("export-real")
    settings = _harness(seeds=(SEED,), dataset="real", raw_dir=raw_dir, output_dir=directory)
    results = rx.run(settings)
    file = directory / rx.METRICS_FILE
    return SimpleNamespace(settings=settings, results=results, directory=directory, file=file,
                           exported=json.loads(file.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# The application
# ---------------------------------------------------------------------------


@pytest.fixture
def db_url(tmp_path) -> str:
    """A fresh, empty SQLite alert store for one test."""
    return f"sqlite:///{(tmp_path / 'skyshield.db').as_posix()}"


@pytest.fixture
def app(service, db_url, tmp_path):
    """A new API application per test: the session's models, an empty alert store, an empty artifacts directory."""
    return create_app(service=service, database_url=db_url, artifacts_path=tmp_path / "artifacts")


@pytest.fixture
def client(app) -> Generator[TestClient, None, None]:
    """A TestClient whose application is started for the duration of the test."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
async def user(service, export, caplog) -> AsyncGenerator[User, None]:
    """NiceGUI's simulated user on the console as the real application serves it.

    NiceGUI's own ``user`` fixture drives ``nicegui.app`` on its own. The console
    is mounted on a FastAPI application, so this fixture starts *that*
    application (``backend.main.app``, the object uvicorn serves) for the test:
    its replay manager, an empty alert store, the session's models and the fast
    experiment export for the Robustness Lab. As NiceGUI's fixture does, it
    fails the test when anything logged an ERROR while the user was active.
    """
    application = backend.main.app
    state = backend.main._APP_STATES[application]  # noqa: SLF001  (the application's own state record)
    state["service"], state["manager"] = service, None
    Path(config.settings.sqlalchemy_url.removeprefix("sqlite:///")).unlink(missing_ok=True)
    (config.DATA.artifacts / rx.METRICS_FILE).write_text(export.file.read_text(encoding="utf-8"), encoding="utf-8")

    async with application.router.lifespan_context(application):
        async with AsyncClient(transport=ASGITransport(application), base_url="http://test") as http:
            simulated = User(http)
            yield simulated
            if simulated.client is not None:
                simulated.client.delete()

    errors = [f"{record.name}: {record.getMessage()}" for record in caplog.get_records("call")
              if record.levelname == "ERROR"]
    assert not errors, "ERROR logs while the user was active:\n" + "\n".join(errors)
