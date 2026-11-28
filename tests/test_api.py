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
from sqlalchemy import create_engine, inspect, text

from backend import database, models
from backend.database import reset as reset_database
from backend.main import create_app, replay_manager_handle
from backend.replay_manager import ReplayManager, default_tracks
from ml_pipeline import config

SPEED = 0.0  # unpaced: the replay loop never sleeps
UPDATE_EVERY = 10
MAX_TRACKS = 3
MAX_MESSAGES = 120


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
# Console support (Phase 5)
# ---------------------------------------------------------------------------


def session_info(client: TestClient, session_id: str) -> dict | None:
    return next((item for item in client.get("/api/v1/replay/sessions").json()["items"]
                 if item["session_id"] == session_id), None)


def wait_until_finished(client: TestClient, session_id: str, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = session_info(client, session_id)
        if info is None or info["status"] not in {"running", "paused"}:
            return info
        time.sleep(0.3)
    raise AssertionError(f"session {session_id} never finished")


def test_console_routes_reject_unknown_sessions(client):
    for route in ("replay/aircraft", "replay/attackable"):
        response = client.get(f"/api/v1/{route}", params={"session_id": "no-such-session"})
        assert response.status_code == 404, response.text
        assert "unknown session" in response.json()["detail"]


def test_tracks_collection_serves_trails_and_latest_verdicts(client):
    session_id = start_replay(client)["session_id"]
    assert wait_until_finished(client, session_id)["status"] == "completed"

    tracks = client.get("/api/v1/tracks", params={"session_id": session_id}).json()["tracks"]
    assert 1 <= len(tracks) <= MAX_TRACKS
    for identity, track in tracks.items():
        assert set(track) == {"latest", "trail"}
        assert track["latest"]["icao24"] == identity
        assert {"timestamp", "latitude", "longitude", "risk_score", "confidence", "severity", "data_source",
                "attack_type", "heading", "velocity", "ml_score", "physics_risk", "cross_source"} <= set(track["latest"])
        assert len(track["trail"]) >= MAX_MESSAGES // UPDATE_EVERY - 1
        for latitude, longitude, risk in track["trail"]:
            assert -90 <= latitude <= 90 and -180 <= longitude <= 180 and 0 <= risk <= 100

    listing = client.get("/api/v1/replay/aircraft", params={"session_id": session_id}).json()["items"]
    assert {item["icao24"] for item in listing} == set(tracks)
    for item in listing:
        assert item["messages"] == MAX_MESSAGES
        assert item["updates"] == len(tracks[item["icao24"]]["trail"])

    identity = sorted(tracks)[0]
    picked = client.get("/api/v1/tracks", params={"session_id": session_id,
                                                   "icao24": f" {identity.upper()} ,ffffff "}).json()["tracks"]
    assert list(picked) == [identity]  # case and whitespace are tolerated, unknown identities ignored


def test_live_aircraft_are_readable_before_the_batch_flush(client):
    """A track just seen on the map must answer the inspector at once, not after the 200-point batch."""
    info = start_replay(client, speed=30.0, update_every=5, max_tracks=1, max_messages_per_track=400)
    session_id = info["session_id"]
    first: dict[str, str] = {}
    seen = threading.Event()

    def listener(event: dict) -> None:
        if event["type"] == "track_update" and not first:
            first.update(icao24=event["icao24"])
            seen.set()

    manager = replay_manager_handle(client.app)
    manager.add_listener(session_id, listener)
    assert seen.wait(timeout=60.0), "no live update arrived"
    manager.remove_listener(session_id, listener)
    try:
        live = session_info(client, session_id)
        assert live["status"] == "running" and live["updates_sent"] >= 1  # live counters, not the end-of-session ones

        response = client.get(f"/api/v1/inspector/{first['icao24']}", params={"session_id": session_id})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["banner"] == config.SAFETY_BANNER and payload["session_id"] == session_id
        assert set(payload["fusion"]) == {"ml_anomaly", "physics", "cross_source"}
        assert all(0.0 <= value <= 1.0 for value in payload["fusion"].values())
        assert payload["timeline"][-1]["icao24"] == first["icao24"]
        assert {"risk_score", "confidence", "severity", "attack_type", "data_source", "provenance_seen",
                "physics_violations", "shap_drivers", "alert", "alert_timestamp"} <= set(payload)
        assert client.get(f"/api/v1/tracks/{first['icao24']}", params={"session_id": session_id}).status_code == 200
        assert client.get("/api/v1/tracks", params={"session_id": session_id}).json()["tracks"]
    finally:
        client.post("/api/v1/replay/stop", json={"session_id": session_id})
    assert client.get("/api/v1/inspector/ffffff", params={"session_id": session_id}).status_code == 404
    assert client.get("/api/v1/inspector/ffffff").status_code == 404


def test_inspector_explanation_belongs_to_its_session(client):
    """An alert from an earlier replay must not explain the same aircraft in a later, clean one."""
    alerted = client.get("/api/v1/alerts", params={"data_source": "simulated_attack", "limit": 1000}).json()["items"]
    assert alerted, "expected the alerts raised by test_live_attack_injection_and_alerts"
    identity = alerted[0]["icao24"]

    # without a session the inspector explains the aircraft's strongest alert, whichever replay raised it
    anywhere = client.get(f"/api/v1/inspector/{identity}").json()
    strongest = max(alert["risk_score"] for alert in alerted if alert["icao24"] == identity)
    assert anywhere["alert"]["icao24"] == identity and anywhere["alert"]["risk_score"] == strongest
    assert anywhere["session_id"] == anywhere["alert"]["session_id"]
    assert anywhere["alert_timestamp"] == anywhere["alert"]["timestamp"] and anywhere["shap_drivers"]

    # the default tracks are deterministic: the same aircraft replay again, this time clean
    fresh = start_replay(client)
    assert wait_until_finished(client, fresh["session_id"])["status"] == "completed"
    clean = client.get(f"/api/v1/inspector/{identity}", params={"session_id": fresh["session_id"]})
    assert clean.status_code == 200, clean.text
    payload = clean.json()
    assert payload["session_id"] == fresh["session_id"]
    # whatever the fresh replay raised is its own (a clean run usually raises nothing at all)
    assert payload["alert"] is None or payload["alert"]["session_id"] == fresh["session_id"]
    assert payload["alert"] is not None or (payload["alert_timestamp"] is None and payload["shap_drivers"] == [])
    # an explicit alert id is honoured only when it belongs to this aircraft in this session
    foreign = client.get(f"/api/v1/inspector/{identity}",
                         params={"session_id": fresh["session_id"], "alert_id": anywhere["alert"]["id"]}).json()
    assert foreign["alert"] is None or foreign["alert"]["session_id"] == fresh["session_id"]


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


def test_listeners_can_be_removed_and_never_break_the_replay(service, tmp_path):
    """The console detaches its listener when a browser client goes away; a broken one is isolated."""
    original_url = database.engine().url.render_as_string(hide_password=True)
    database.init(f"sqlite:///{(tmp_path / 'listeners.db').as_posix()}")
    received: dict[str, list[str]] = {"kept": [], "removed": []}

    def broken(event: dict) -> None:
        raise RuntimeError("a broken listener")

    def kept(event: dict) -> None:
        received["kept"].append(event["type"])

    async def removed(event: dict) -> None:
        received["removed"].append(event["type"])

    async def scenario() -> None:
        manager = ReplayManager(service)
        manager.start(speed=0.0, update_every=5, max_tracks=1, max_messages_per_track=400, session_id="one")
        for listener in (broken, kept, removed):  # sync and async, the healthy and the broken, on one session
            manager.add_listener("one", listener)
        session = manager._sessions["one"]
        while len(received["kept"]) < 2 and not session.task.done():  # noqa: SLF001  (wait for the replay itself)
            await asyncio.sleep(0.05)
        assert "track_update" in received["kept"]  # the broken one stopped neither the replay nor the others

        manager.remove_listener("one", removed)
        await asyncio.sleep(0.1)  # async listeners are scheduled as tasks: let the ones already queued land
        landed, kept_before = len(received["removed"]), len(received["kept"])
        await session.task
        await asyncio.sleep(0.1)
        assert len(received["kept"]) > kept_before and "session" in received["kept"]  # the replay carried on
        assert len(received["removed"]) == landed  # detached: nothing new reached it

    try:
        asyncio.run(scenario())
    finally:
        database.init(original_url)


def test_database_from_an_older_version_gains_the_new_columns(tmp_path):
    """``create_all`` never alters tables, so a database file kept across versions is upgraded in place."""
    path = tmp_path / "legacy.db"
    url = f"sqlite:///{path.as_posix()}"
    engine = create_engine(url)
    with engine.begin() as connection:  # the table as an earlier version wrote it: no inspector columns
        connection.execute(text(
            "CREATE TABLE track_point (id INTEGER PRIMARY KEY, session_id VARCHAR(64), icao24 VARCHAR(6), "
            "timestamp VARCHAR(40), latitude FLOAT, longitude FLOAT, altitude FLOAT, velocity FLOAT, heading FLOAT, "
            "vertical_rate FLOAT, risk_score FLOAT, confidence FLOAT, severity VARCHAR(16), attack_type VARCHAR(32), "
            "data_source VARCHAR(32), is_alert BOOLEAN)"
        ))
        connection.execute(text(
            "INSERT INTO track_point (session_id, icao24, timestamp, latitude, longitude) "
            "VALUES ('legacy', '41a992', '2026-01-01T00:00:00', 40.0, -74.0)"
        ))
    engine.dispose()

    database.init(url)
    try:
        columns = {column["name"] for column in inspect(database.engine()).get_columns("track_point")}
        assert {"ml_score", "physics_risk", "physics_rules", "cross_source", "family_confidence"} <= columns
        assert {"replay_session", "alert"} <= set(inspect(database.engine()).get_table_names())
        with database.session_scope() as session:
            row = session.query(models.TrackPoint).filter_by(session_id="legacy").one()
            assert row.cross_source is None and row.physics_rules is None  # old rows read as never written
    finally:
        reset_database()


def test_latency_of_a_full_update(service):
    tracks = default_tracks()
    report = service.verify_latency(tracks, updates=6)
    assert report["max_ms"] < config.MAX_PER_UPDATE_LATENCY_S * 1000.0
    assert report["updates"] >= 3
