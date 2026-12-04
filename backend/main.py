"""The SkyShield FastAPI application: REST, WebSocket and persistence wiring.

Routes are registered before any UI mount, per the note in ``backend/__init__``.
Run from the repository root::

    python -m backend.main                       # serves on settings host/port
    python scripts/run_all.py serve -- --reload  # the same, reloaded on every edit

Both start the server with a single inference thread (``OMP_NUM_THREADS=1``):
one update infers one window, where the OpenMP thread pools of the detectors
add scheduling jitter but no speed. A plain ``uvicorn backend.main:app`` also
works and keeps the libraries' defaults.
"""

from __future__ import annotations

import json
import os
import weakref

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend import database, models
from backend.inference_service import InferenceService
from backend.replay_manager import INJECTABLE_FAMILIES, ReplayManager
from ml_pipeline import config

API = config.API_PREFIX
VERSION = config.PROJECT_VERSION

#: Per-application state (service, replay manager, artifacts path), keyed by
#: app so the in-process console can reach the same manager the API uses.
_APP_STATES: dict[Any, Any] = weakref.WeakKeyDictionary()


def replay_manager_handle(app: FastAPI | None = None) -> ReplayManager:
    """The live :class:`ReplayManager` of ``app`` (the mounted console's bridge)."""
    state = _APP_STATES.get(app if app is not None else _default_app())
    if state is None or state["manager"] is None:
        raise RuntimeError("application not started; the replay manager exists after startup")
    return state["manager"]


def inference_service(app: FastAPI | None = None) -> InferenceService:
    """The loaded :class:`InferenceService` of ``app``."""
    state = _APP_STATES.get(app if app is not None else _default_app())
    if state is None or state["service"] is None:
        raise RuntimeError("application not started; models exist after startup")
    return state["service"]


def _default_app() -> FastAPI:
    from backend.main import app

    return app


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class AttackRequest(BaseModel):
    session_id: str = Field(description="the live session to inject into")
    family: str = Field(description=f"one of {INJECTABLE_FAMILIES}")
    target: str | None = Field(default=None, description="victim icao24; chosen automatically when omitted")
    messages: int = Field(default=60, ge=2, le=600)


class PreArmedAttack(AttackRequest):
    """Attacks armed before the replay starts; ``session_id`` is ignored."""


class ReplayStartRequest(BaseModel):
    speed: float = Field(default=20.0, ge=0, description="replay speed multiplier; 0 runs unpaced")
    update_every: int = Field(default=5, ge=1, le=50)
    max_tracks: int = Field(default=6, ge=1, le=32)
    max_messages_per_track: int = Field(default=400, ge=30, le=2400)
    seed: int = Field(default=config.DEFAULT_SEED)
    attacks: list[PreArmedAttack] = Field(default_factory=list)


class ReplayStopRequest(BaseModel):
    session_id: str


class ReplaySpeedRequest(BaseModel):
    session_id: str
    speed: float = Field(ge=0, le=200)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    service: InferenceService | None = None,
    database_url: str | None = None,
    artifacts_path: Path | str | None = None,
    bootstrap_if_missing: bool = True,
) -> FastAPI:
    """Build the API. Tests inject a ready ``service`` and a temporary database."""
    app = FastAPI(
        title="SkyShield API",
        version=VERSION,
        description=f"{config.SAFETY_BANNER}. Software simulation only; not an operational system.",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    )

    state: dict[str, Any] = {"service": service, "manager": None, "artifacts_path": artifacts_path}
    _APP_STATES[app] = state  # lets the in-process console reach the live manager

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        database.init(database_url or config.settings.sqlalchemy_url)
        if state["service"] is None:
            serving_dir = config.DATA.models / "serving"
            if bootstrap_if_missing:
                state["service"] = InferenceService.prepare(serving_dir)  # loads, or trains once
            else:
                state["service"] = InferenceService.load(serving_dir)
        state["manager"] = ReplayManager(state["service"])
        state["latency"] = None  # populated lazily by /health
        yield
        if state["manager"] is not None:
            state["manager"].close()

    app.router.lifespan_context = lifespan

    @app.middleware("http")
    async def _banner_header(request, call_next):
        response = await call_next(request)
        # HTTP headers are latin-1: the em-dash banner lives in bodies, the
        # status constant in the header.
        response.headers["X-SkyShield-Status"] = config.OPERATIONAL_STATUS
        return response

    def manager() -> ReplayManager:
        if state["manager"] is None:
            raise HTTPException(status_code=503, detail="service still starting")
        return state["manager"]

    # -- health ---------------------------------------------------------------

    @app.get(f"{API}/health", tags=["system"])
    def health() -> dict:
        service: InferenceService | None = state["service"]
        if state.get("latency") is None and service is not None:
            from backend.replay_manager import cached_default_tracks

            tracks = cached_default_tracks()  # never generate the sample inside /health
            if tracks:
                try:
                    state["latency"] = service.verify_latency(tracks, updates=4)
                except Exception:  # health must never fail on a measurement
                    state["latency"] = {"available": False}
            else:
                state["latency"] = {"available": False, "detail": "no cached tracks yet; latency verified on replay"}
        return {
            "status": "ok",
            "banner": config.SAFETY_BANNER,
            "version": VERSION,
            "models_loaded": service is not None,
            "models": sorted(service.meta.keys()) if service else [],
            "latency": state.get("latency"),
            "database": database.engine().url.render_as_string(hide_password=True),
        }

    # -- replay ---------------------------------------------------------------

    @app.post(f"{API}/replay/start", status_code=201, tags=["replay"])
    async def replay_start(request: ReplayStartRequest) -> dict:
        replay = manager()
        info = replay.start(
            speed=request.speed, update_every=request.update_every,
            max_tracks=request.max_tracks, max_messages_per_track=request.max_messages_per_track,
            seed=request.seed,
        )
        for attack in request.attacks:
            try:
                replay.inject_attack(info["session_id"], attack.family, attack.target, messages=attack.messages)
            except (KeyError, RuntimeError, ValueError) as error:
                raise HTTPException(status_code=409, detail=f"pre-armed attack rejected: {error}") from error
        return replay.session_info(info["session_id"])

    @app.post(f"{API}/replay/stop", tags=["replay"])
    def replay_stop(request: ReplayStopRequest) -> dict:
        try:
            info = manager().stop(request.session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown session {request.session_id}") from None
        return info

    @app.get(f"{API}/replay/sessions", tags=["replay"])
    def replay_sessions() -> dict:
        return {"banner": config.SAFETY_BANNER, "items": manager().list_sessions()}

    @app.post(f"{API}/replay/pause", tags=["replay"])
    def replay_pause(request: ReplayStopRequest) -> dict:
        try:
            return manager().pause(request.session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown session {request.session_id}") from None
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None

    @app.post(f"{API}/replay/resume", tags=["replay"])
    def replay_resume(request: ReplayStopRequest) -> dict:
        try:
            return manager().resume(request.session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown session {request.session_id}") from None
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None

    @app.post(f"{API}/replay/speed", tags=["replay"])
    def replay_speed(request: ReplaySpeedRequest) -> dict:
        try:
            return manager().set_speed(request.session_id, request.speed)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown session {request.session_id}") from None
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

    # -- tracks and alerts ------------------------------------------------------

    @app.get(f"{API}/tracks/{{icao24}}", tags=["tracks"])
    def track(icao24: str, session_id: str | None = None, limit: int = Query(default=500, ge=1, le=5000),
              db: Session = Depends(database.get_session)) -> dict:
        query = db.query(models.TrackPoint).filter(models.TrackPoint.icao24 == icao24.lower())
        if session_id:
            query = query.filter(models.TrackPoint.session_id == session_id)
        points = query.order_by(models.TrackPoint.timestamp).limit(limit).all()
        if not points:
            raise HTTPException(status_code=404, detail=f"no track points for {icao24}")
        timeline = [
            {"timestamp": point.timestamp, "risk_score": point.risk_score, "confidence": point.confidence,
             "severity": point.severity, "is_alert": point.is_alert}
            for point in points
        ]
        return {
            "banner": config.SAFETY_BANNER,
            "icao24": icao24.lower(),
            "session_id": session_id,
            "points": [point.as_dict() for point in points],
            "risk_timeline": timeline,
            "max_risk": max((point.risk_score or 0.0) for point in points),
        }

    @app.get(f"{API}/alerts", tags=["alerts"])
    def alerts(
        severity: str | None = None,
        attack_type: str | None = None,
        data_source: str | None = None,
        session_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(database.get_session),
    ) -> dict:
        query = db.query(models.Alert)
        for column, value in (("severity", severity), ("attack_type", attack_type),
                              ("data_source", data_source), ("session_id", session_id)):
            if value:
                query = query.filter(getattr(models.Alert, column) == value)
        total = query.count()
        rows = query.order_by(models.Alert.id.desc()).offset(offset).limit(limit).all()
        return {
            "banner": config.SAFETY_BANNER,
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [row.as_dict() for row in rows],
        }

    @app.get(f"{API}/alerts/{{alert_id}}/explain", tags=["alerts"])
    def explain_alert(alert_id: int, db: Session = Depends(database.get_session)) -> dict:
        alert = db.get(models.Alert, alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"unknown alert {alert_id}")
        payload = alert.as_dict()
        return {
            "banner": config.SAFETY_BANNER,
            "alert": {key: payload[key] for key in ("id", "session_id", "icao24", "timestamp", "risk_score",
                                                    "confidence", "severity", "attack_type", "data_source")},
            "physics_violations": payload["physics_violations"],
            "shap_drivers": payload["shap_drivers"],
            "top_driver": payload["shap_drivers"][0]["description"] if payload["shap_drivers"] else None,
            "cross_source_residual": {
                "score": float(payload.get("cross_source") or 0.0),
                "interpretation": (
                    "high ADS-B/GNSS position divergence"
                    if (payload.get("cross_source") or 0.0) > 0.5
                    else "ADS-B and GNSS positions consistent"
                ),
                "unit": "normalised 0-1 (1 = 1000 m divergence)",
            },
        }

    # -- attack simulation --------------------------------------------------------

    @app.post(f"{API}/simulate/attack", status_code=202, tags=["attacks"])
    def simulate_attack(request: AttackRequest) -> dict:
        replay = manager()
        if not replay.exists(request.session_id):
            raise HTTPException(status_code=404, detail=f"unknown session {request.session_id}")
        try:
            description = replay.inject_attack(
                request.session_id, request.family,
                None if request.target is None else request.target.lower(), messages=request.messages,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {"banner": config.SAFETY_BANNER, "injected": True, "attack": description}

    # -- experiments ------------------------------------------------------------

    @app.get(f"{API}/experiments/metrics", tags=["experiments"])
    def experiment_metrics() -> dict:
        candidate = Path(state["artifacts_path"] or config.DATA.artifacts)
        # the parameter (and the default) is the artifacts directory; a full
        # file path is accepted too
        path = candidate if candidate.suffix == ".json" else candidate / "experiment_metrics.json"
        if not path.is_file():
            return {"banner": config.SAFETY_BANNER, "available": False,
                    "detail": f"no experiment export at {path}; run scripts.run_experiments first"}
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {"banner": config.SAFETY_BANNER, "available": True, "export": payload}

    # -- console support -------------------------------------------------------

    def unknown_session(session_id: str | None) -> HTTPException:
        return HTTPException(status_code=404, detail=f"unknown session {session_id}")

    @app.get(f"{API}/replay/aircraft", tags=["replay"])
    def replay_aircraft(session_id: str, db: Session = Depends(database.get_session)) -> dict:
        """The aircraft of one session with their latest verdict and provenance."""
        replay = manager()
        if not replay.exists(session_id):
            raise unknown_session(session_id)
        replay.flush(session_id)  # live aircraft may still be in the write buffer
        points = db.query(models.TrackPoint).filter(models.TrackPoint.session_id == session_id).order_by(models.TrackPoint.id).all()
        latest: dict[str, models.TrackPoint] = {}
        counts: dict[str, int] = {}
        for point in points:
            latest[point.icao24] = point
            counts[point.icao24] = counts.get(point.icao24, 0) + 1
        planned = replay.plan(session_id)
        items = [
            {**latest[identity].as_dict(), "updates": counts[identity], "messages": planned.get(identity)}
            for identity, point in latest.items()
        ]
        return {"banner": config.SAFETY_BANNER, "session_id": session_id, "items": items}

    @app.get(f"{API}/replay/attackable", tags=["replay"])
    def replay_attackable(session_id: str) -> dict:
        """Aircraft a live attack can still target: ``{icao24: messages_remaining}``."""
        replay = manager()
        if not replay.exists(session_id):
            raise unknown_session(session_id)
        return {"banner": config.SAFETY_BANNER, "session_id": session_id, "items": replay.attackable(session_id)}

    @app.get(f"{API}/tracks", tags=["tracks"])
    def tracks(
        icao24: str | None = Query(default=None, description="comma-separated identities; every session aircraft when omitted"),
        session_id: str | None = Query(default=None),
        limit: int = Query(default=4000, ge=1, le=20000),
        db: Session = Depends(database.get_session),
    ) -> dict:
        """Persisted trajectories of several aircraft at once (the console's trails).

        Each entry carries the aircraft's latest full verdict and its trail as
        ``[latitude, longitude, risk_score]`` rows in arrival order.
        """
        replay = manager()
        if session_id and replay.exists(session_id):
            replay.flush(session_id)
        query = db.query(models.TrackPoint)
        if session_id:
            query = query.filter(models.TrackPoint.session_id == session_id)
        identities = [identity.strip().lower() for identity in (icao24 or "").split(",") if identity.strip()]
        if identities:
            query = query.filter(models.TrackPoint.icao24.in_(identities))
        grouped: dict[str, list[models.TrackPoint]] = {}
        for point in query.order_by(models.TrackPoint.id).limit(limit).all():
            grouped.setdefault(point.icao24, []).append(point)
        return {
            "banner": config.SAFETY_BANNER, "session_id": session_id,
            "tracks": {
                identity: {
                    "latest": rows[-1].as_dict(),
                    "trail": [[point.latitude, point.longitude, point.risk_score] for point in rows],
                }
                for identity, rows in grouped.items()
            },
        }

    @app.get(f"{API}/inspector/{{icao24}}", tags=["tracks"])
    def inspector(icao24: str, session_id: str | None = None,
                  alert_id: int | None = None, db: Session = Depends(database.get_session)) -> dict:
        """Everything the inspector drawer shows for one aircraft.

        The fusion breakdown is read back from the persisted track point, so
        the console shows the evidence the detector actually used.
        """
        identity = icao24.strip().lower()
        if session_id and manager().exists(session_id):
            manager().flush(session_id)  # before the first read, so a live aircraft is never "unknown"

        query = db.query(models.TrackPoint).filter(models.TrackPoint.icao24 == identity)
        if session_id:
            query = query.filter(models.TrackPoint.session_id == session_id)
        points = query.order_by(models.TrackPoint.id).all()
        if not points:
            raise HTTPException(status_code=404, detail=f"no track points for {identity}")

        # The explanation belongs to the track it was raised on: with a session given, an
        # alert from an earlier replay of the same aircraft must never leak in.
        alerts = db.query(models.Alert).filter(models.Alert.icao24 == identity)
        if session_id:
            alerts = alerts.filter(models.Alert.session_id == session_id)
        alert = db.get(models.Alert, alert_id) if alert_id is not None else None
        if alert is not None and (alert.icao24 != identity or (session_id and alert.session_id != session_id)):
            alert = None
        if alert is None:
            alert = alerts.order_by(models.Alert.risk_score.desc()).first()
        if alert is not None and session_id is None:
            points = [point for point in points if point.session_id == alert.session_id]

        latest = points[-1]
        return {
            "banner": config.SAFETY_BANNER,
            "icao24": identity,
            "session_id": latest.session_id,
            "risk_score": float(latest.risk_score or 0.0),
            "confidence": float(latest.confidence or 0.0),
            "severity": latest.severity or "normal",
            "attack_type": latest.attack_type or "",
            "data_source": latest.data_source,
            "family_confidence": latest.family_confidence,
            "provenance_seen": sorted({point.data_source for point in points}),
            "fusion": {
                "ml_anomaly": float(latest.ml_score or 0.0),
                "physics": float(latest.physics_risk or 0.0),
                "cross_source": float(latest.cross_source or 0.0),
            },
            "physics_violations": [rule for rule in (alert.physics_violations_json if alert is not None
                                                      else latest.physics_rules or "[]").strip("[]").replace('"', "").split(",") if rule],
            "shap_drivers": json.loads(alert.shap_drivers_json) if alert is not None else [],
            "alert": alert.as_dict() if alert is not None else None,
            "alert_timestamp": alert.timestamp if alert is not None else None,
            "timeline": [point.as_dict() for point in points],
        }

    # -- websocket stream ----------------------------------------------------------

    @app.websocket(config.WS_STREAM_PATH)
    async def stream(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        replay = manager()
        if not replay.exists(session_id):
            await websocket.send_json({"type": "error", "banner": config.SAFETY_BANNER,
                                       "detail": f"unknown session {session_id}; start one at {API}/replay/start"})
            await websocket.close(code=4404)
            return
        queue = replay.subscribe(session_id)
        try:
            await websocket.send_json({"type": "session", "banner": config.SAFETY_BANNER, "session_id": session_id,
                                       "status": replay.status(session_id)})
            while True:
                event = await queue.get()
                await websocket.send_json(event)
        except WebSocketDisconnect:
            pass
        finally:
            replay.unsubscribe(session_id, queue)

    return app


def _mount_console(app: FastAPI) -> None:
    """Mount the NiceGUI operator console. Called after every route exists.

    The console must come last: ``ui.run_with`` mounts at ``/`` and claims any
    path no earlier route owns.
    """
    from ui import console

    console.mount(app)


app = create_app()
_mount_console(app)


def main() -> None:
    """Serve the API and the mounted console with uvicorn."""
    import uvicorn

    uvicorn.run("backend.main:app", host=config.settings.host, port=config.settings.port,
                log_level=config.settings.log_level.lower(), reload=config.settings.reload)


if __name__ == "__main__":
    main()
