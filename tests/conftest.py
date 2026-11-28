"""Fixtures shared by every test module."""

from __future__ import annotations

import pytest

from backend.inference_service import InferenceService
from ml_pipeline import config


@pytest.fixture(scope="session")
def service(tmp_path_factory) -> InferenceService:
    """A small serving model set, bootstrapped once for the whole run (bootstrapping takes tens of seconds)."""
    models_dir = tmp_path_factory.mktemp("serving")
    return InferenceService.bootstrap(models_dir, seed=config.DEFAULT_SEED, clf_epochs=4)
