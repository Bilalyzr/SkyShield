"""The SkyShield FastAPI application: REST, WebSocket and persistence wiring.

Routes are registered before any UI mount, per the note in ``backend/__init__``.
Run from the repository root::

    python -m backend.main            # serves on settings host/port
    uvicorn backend.main:app          # equivalent
"""

from __future__ import annotations

import json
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

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        database.init(database_url or config.settings.sqlalchemy_url)
        if state["service"] is None:
            serving_dir = config.DATA.models / "serving"
            try:
                state["service"] = InferenceService.load(serving_dir)
            except FileNotFoundError:
                if not bootstrap_if_missing:
                    raise
                state["service"] = InferenceService.bootstrap(serving_dir)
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


app = create_app()


def main() -> None:
    """Serve the API with uvicorn (the NiceGUI console mounts here in a later phase)."""
    import uvicorn

    uvicorn.run("backend.main:app", host=config.settings.host, port=config.settings.port,
                log_level=config.settings.log_level.lower(), reload=config.settings.reload)


if __name__ == "__main__":
    main()
