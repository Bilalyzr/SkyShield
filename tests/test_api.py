"""Phase 4: REST endpoints, WebSocket streaming and persistence.

One module fixture bootstraps a small serving model set and one app instance
on a temporary database; every test runs against them through the FastAPI
TestClient. Replays run unpaced (speed 0) with few updates so the whole
module finishes in well under two minutes.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.database import reset as reset_database
from backend.inference_service import InferenceService
from backend.main import create_app
from backend.replay_manager import ReplayManager, default_tracks
from ml_pipeline import config

SPEED = 0.0  # unpaced: the replay loop never sleeps
UPDATE_EVERY = 10
MAX_TRACKS = 3
MAX_MESSAGES = 120


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> InferenceService:
    models_dir = tmp_path_factory.mktemp("serving")
    return InferenceService.bootstrap(models_dir, seed=config.DEFAULT_SEED, clf_epochs=4)


@pytest.fixture(scope="module")
def client(service, tmp_path_factory) -> TestClient:
    database_url = f"sqlite:///{(tmp_path_factory.mktemp('db') / 'skyshield.db').as_posix()}"
    artifacts = tmp_path_factory.mktemp("artifacts")
    app = create_app(service=service, database_url=database_url, artifacts_path=artifacts)
    with TestClient(app) as test_client:
        yield test_client
    reset_database()


def start_replay(client: TestClient, **overrides) -> dict:
    payload = {"speed": SPEED, "update_every": UPDATE_EVERY, "max_tracks": MAX_TRACKS,
               "max_messages_per_track": MAX_MESSAGES, **overrides}
    response = client.post("/api/v1/replay/start", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


# ---------------------------------------------------------------------------
# Health and system
# ---------------------------------------------------------------------------


def test_health_reports_banner_models_and_latency(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["banner"] == config.SAFETY_BANNER
    assert payload["models_loaded"] is True
    assert "bootstrap" in payload["models"]
    assert response.headers["X-Skyshield-Status"] == config.OPERATIONAL_STATUS


def test_experiments_metrics_reports_absence_for_an_empty_directory(client):
    payload = client.get("/api/v1/experiments/metrics").json()
    assert payload["available"] is False
    assert "run_experiments" in payload["detail"]


def test_experiments_metrics_serves_an_existing_export(service, tmp_path_factory):
    export = {"experiments": {"E1": {"xgboost": {"detection_rate": {"mean": 0.5}}}}}
    artifacts = tmp_path_factory.mktemp("artifacts-with-export")
    (artifacts / "experiment_metrics.json").write_text(json.dumps(export), encoding="utf-8")

    from backend import database

    original_url = database.engine().url.render_as_string(hide_password=True)  # restore the module binding afterwards
    database_url = f"sqlite:///{(tmp_path_factory.mktemp('db2') / 'skyshield.db').as_posix()}"
    try:
        with TestClient(create_app(service=service, database_url=database_url, artifacts_path=artifacts)) as reader:
            payload = reader.get("/api/v1/experiments/metrics").json()
    finally:
        database.init(original_url)
    assert payload["available"] is True
    assert payload["export"] == export
    assert payload["banner"] == config.SAFETY_BANNER


# ---------------------------------------------------------------------------
# Replay lifecycle
# ---------------------------------------------------------------------------


def test_replay_start_stop_and_unknown_session(client):
    info = start_replay(client)
    assert info["status"] == "running"
    assert info["speed"] == SPEED
    session_id = info["session_id"]

    stopped = client.post("/api/v1/replay/stop", json={"session_id": session_id})
    assert stopped.status_code == 200
    assert stopped.json()["status"] in {"stopped", "completed"}  # the loop may already have finished

    unknown = client.post("/api/v1/replay/stop", json={"session_id": "does-not-exist"})
    assert unknown.status_code == 404

    bad = client.post("/api/v1/replay/start", json={"speed": -1})
    assert bad.status_code == 422


def test_replay_completes_and_persists(client):
    info = start_replay(client)
    session_id = info["session_id"]

    # points flush in batches, so they become queryable once the session finishes
    identities = list(default_tracks())[:MAX_TRACKS]
    persisted: set[str] = set()
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline and not persisted:
        for identity in identities:
            if client.get(f"/api/v1/tracks/{identity}", params={"session_id": session_id}).status_code == 200:
                persisted.add(identity)
        time.sleep(0.3)
    assert persisted, "no track points were persisted"
    payload = client.get(f"/api/v1/tracks/{sorted(persisted)[0]}", params={"session_id": session_id}).json()
    assert len(payload["points"]) >= MAX_MESSAGES // UPDATE_EVERY - 2
    assert payload["risk_timeline"][0]["risk_score"] >= 0.0


# ---------------------------------------------------------------------------
# WebSocket streaming
# ---------------------------------------------------------------------------


def test_websocket_streams_updates_and_alerts(client):
    info = start_replay(client, attacks=[{"session_id": "unused", "family": "drift", "messages": 60}])
    session_id = info["session_id"]

    events = []
    with client.websocket_connect(f"/ws/stream/{session_id}") as socket:
        first = socket.receive_json()
        assert first["type"] == "session" and first["banner"] == config.SAFETY_BANNER
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            try:
                event = socket.receive_json()
            except Exception:
                break
            events.append(event)
            if event["type"] == "session" and event["status"] in {"completed", "stopped"}:
                break
            if len(events) > 400:
                break

    types = {event["type"] for event in events}
    assert "track_update" in types
    updates = [event for event in events if event["type"] == "track_update"]
    for update in updates:
        assert 0.0 <= update["risk_score"] <= 100.0
        assert 0.0 <= update["confidence"] <= 1.0
        assert update["severity"] in {"low", "medium", "high", "critical"}
        assert update["latency_ms"] < config.MAX_PER_UPDATE_LATENCY_S * 1000.0
        assert "banner" in update
    if "alert" in types:
        alert = next(event for event in events if event["type"] == "alert")
        assert alert["risk_score"] >= 0 and alert["shap_drivers"] is not None


def test_websocket_rejects_unknown_session(client):
    with client.websocket_connect("/ws/stream/nope") as socket:
        event = socket.receive_json()
        assert event["type"] == "error"


# ---------------------------------------------------------------------------
# Live attack injection
# ---------------------------------------------------------------------------


def test_live_attack_injection_and_alerts(client):
    info = start_replay(client, max_messages_per_track=400, update_every=5)
    session_id = info["session_id"]

    injected = client.post("/api/v1/simulate/attack", json={
        "session_id": session_id, "family": "drift", "messages": 80})
    assert injected.status_code == 202, injected.text
    description = injected.json()["attack"]
    assert description["family"] == "drift" and description["messages"] == 80

    ghost = client.post("/api/v1/simulate/attack", json={
        "session_id": session_id, "family": "ghost", "messages": 60})
    assert ghost.status_code == 202
    ghost_id = ghost.json()["attack"]["icao24"]
    assert ghost_id not in default_tracks()

    pgd = client.post("/api/v1/simulate/attack", json={
        "session_id": session_id, "family": "pgd", "messages": 40})
    assert pgd.status_code == 202
    assert pgd.json()["attack"]["epsilon"] > 0

    unknown_family = client.post("/api/v1/simulate/attack", json={
        "session_id": session_id, "family": "jamming"})
    assert unknown_family.status_code == 422

    unknown_session = client.post("/api/v1/simulate/attack", json={
        "session_id": "ghost-session", "family": "drift"})
    assert unknown_session.status_code == 404

    # let the replay process the injected traffic, then look for attacked evidence
    deadline = time.monotonic() + 90.0
    attacked = []
    while time.monotonic() < deadline:
        attacked = client.get("/api/v1/alerts", params={"data_source": "simulated_attack"}).json()["items"]
        if attacked:
            break
        time.sleep(0.4)
    assert attacked, "no alerts ever surfaced from the injected attacks"
    for alert in attacked:
        assert alert["data_source"] == config.DataSource.SIMULATED_ATTACK.value
        assert alert["attack_type"]


def test_alerts_filtering_and_explanation(client):
    all_alerts = client.get("/api/v1/alerts", params={"limit": 1000}).json()
    assert all_alerts["total"] > 0

    severities = {alert["severity"] for alert in all_alerts["items"]}
    chosen = sorted(severities)[0]
    filtered = client.get("/api/v1/alerts", params={"severity": chosen}).json()
    assert filtered["total"] > 0
    assert {alert["severity"] for alert in filtered["items"]} == {chosen}

    for tag in ("simulated_attack", "adversarial_perturbed"):
        by_source = client.get("/api/v1/alerts", params={"data_source": tag}).json()
        for alert in by_source["items"]:
            assert alert["data_source"] == tag

    alert_id = all_alerts["items"][0]["id"]
    explanation = client.get(f"/api/v1/alerts/{alert_id}/explain").json()
    assert explanation["banner"] == config.SAFETY_BANNER
    assert explanation["alert"]["id"] == alert_id
    assert isinstance(explanation["physics_violations"], list)
    assert isinstance(explanation["shap_drivers"], list)
    for driver in explanation["shap_drivers"]:
        assert driver["description"]
        assert driver["rank"] >= 1

    missing = client.get("/api/v1/alerts/999999/explain")
    assert missing.status_code == 404


def test_tracks_endpoint_returns_risk_timeline(client):
    alerts = client.get("/api/v1/alerts", params={"limit": 1}).json()["items"]
    assert alerts
    identity = alerts[0]["icao24"]
    payload = client.get(f"/api/v1/tracks/{identity.upper()}", params={"limit": 50}).json()
    assert payload["icao24"] == identity
    assert payload["points"] and len(payload["risk_timeline"]) == len(payload["points"])
    assert payload["max_risk"] >= 0
    for point in payload["points"]:
        assert point["data_source"] in {tag.value for tag in config.DataSource}

    absent = client.get("/api/v1/tracks/ffffff")
    assert absent.status_code == 404


# ---------------------------------------------------------------------------
# Manager-level behaviour
# ---------------------------------------------------------------------------


def test_in_process_listener_receives_events(service, tmp_path):
    """The NiceGUI subscription path: plain callables, no WebSocket."""
    from backend import database
    from backend.models import Alert, TrackPoint

    database.init(f"sqlite:///{(tmp_path / 'listener.db').as_posix()}")
    manager = ReplayManager(service)
    received: list[dict] = []
    ready = threading.Event()

    def listener(event: dict) -> None:
        received.append(event)
        ready.set()

    async def run() -> None:
        info = manager.start(speed=0.0, update_every=10, max_tracks=2, max_messages_per_track=80,
                             session_id="listener-session")
        manager.add_listener(info["session_id"], listener)
        await manager._sessions[info["session_id"]].task

    asyncio.run(run())
    assert ready.wait(timeout=5.0)
    types = {event["type"] for event in received}
    assert "track_update" in types and "session" in types

    with database.session_scope() as session:
        points = session.query(TrackPoint).filter_by(session_id="listener-session").count()
        alerts = session.query(Alert).filter_by(session_id="listener-session").count()
    assert points > 0
    assert alerts >= 0  # clean traffic may raise nothing; alerts are covered above


def test_latency_of_a_full_update(service):
    tracks = default_tracks()
    report = service.verify_latency(tracks, updates=6)
    assert report["max_ms"] < config.MAX_PER_UPDATE_LATENCY_S * 1000.0
    assert report["updates"] >= 3
