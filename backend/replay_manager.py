"""Async replay engine: recorded traffic streamed with live attack injection.

One asyncio task per session walks every aircraft's messages in timestamp
order and emits an update every ``update_every`` messages. Each update runs
the full inference path (features, physics, ML, fusion), is persisted as a
:class:`backend.models.TrackPoint`, and is broadcast to every subscriber:
WebSocket queues and in-process listeners (the NiceGUI console subscribes
this way in a later phase).

Attacks can be armed before the replay starts or injected on demand into a
live session. Injected families:

- ``ghost`` spawns a shadow aircraft under a fresh identity next to a victim;
- ``drift`` displaces the target's remaining positions progressively;
- ``replay`` re-emits an earlier segment of the target after its last message;
- ``icao_spoofing`` continues the victim's path under a donor identity;
- ``pgd`` perturbs the target's reported velocity, track and vertical rate for
  the next messages in the PGD direction against the sequence classifier —
  the position stays true, so the evasion attempt itself creates the
  course-versus-track mismatch a defender can see.

Everything is software simulation over recorded data; injected rows carry the
`simulated_attack` (or `adversarial_perturbed` for PGD) provenance tag.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backend import database, models
from backend.inference_service import InferenceService
from ml_pipeline import adversarial_lab, config, features, geo, ingestion

_log = logging.getLogger("skyshield.replay")

INJECTABLE_FAMILIES = ("ghost", "drift", "replay", "icao_spoofing", "pgd")
DEFAULT_UPDATE_EVERY = 5
DEFAULT_MAX_TRACKS = 8
DEFAULT_MAX_MESSAGES_PER_TRACK = 400
POINT_FLUSH_BATCH = 200
MAX_STEP_WAIT = 5.0
"""Longest wall-clock wait for a single message (seconds). A longer coverage
gap between two messages is skipped: the stream then waits this long once and
continues at its normal pace instead of bursting to catch up."""

_default_tracks_cache: dict[str, pd.DataFrame] | None = None


def default_tracks() -> dict[str, pd.DataFrame]:
    """The bootstrap clean dataset, split per aircraft and cached process-wide."""
    global _default_tracks_cache
    if _default_tracks_cache is None:
        from scripts import generate_sample_data as generator

        clean = ingestion.ingest(generator.generate(generator.GeneratorConfig(flights_per_cell=1, days=3)).adsb).frame
        _default_tracks_cache = {
            str(identity): frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
            for identity, frame in clean.groupby("icao24", sort=True)
        }
    return _default_tracks_cache


def cached_default_tracks() -> dict[str, pd.DataFrame] | None:
    """The cached tracks, or None when generating them would take seconds."""
    return _default_tracks_cache


@dataclass
class _SessionState:
    session_id: str
    tracks: dict[str, pd.DataFrame]
    prefixes: dict[str, list[pd.DataFrame]] = field(default_factory=dict)
    schedule: list[tuple[str, int]] = field(default_factory=list)
    """(icao24, row index) in emission order; injections append to it."""
    source_rows: dict[str, pd.DataFrame] = field(default_factory=dict)
    queues: set[asyncio.Queue] = field(default_factory=set)
    listeners: list = field(default_factory=list)
    speed: float = 20.0
    update_every: int = DEFAULT_UPDATE_EVERY
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    pause_event: asyncio.Event = field(default_factory=asyncio.Event)
    """Set while paused; the loop parks on it before the next message."""
    task: asyncio.Task | None = None
    updates_sent: int = 0
    alerts_raised: int = 0
    attacks_injected: int = 0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(config.DEFAULT_SEED))
    used_identities: set[str] = field(default_factory=set)
    pending_points: list = field(default_factory=list)
    """Track points computed but not yet written; flushed in batches or on demand."""
    write_lock: threading.Lock = field(default_factory=threading.Lock)
    """Serialises the loop's appends against on-demand flushes from API threads."""


class ReplayManager:
    """Owns the live sessions; one instance lives in the application state."""

    def __init__(self, service: InferenceService):
        self.service = service
        self._sessions: dict[str, _SessionState] = {}

    # -- session lifecycle -------------------------------------------------

    def start(
        self,
        *,
        tracks: dict[str, pd.DataFrame] | None = None,
        speed: float = 20.0,
        update_every: int = DEFAULT_UPDATE_EVERY,
        max_tracks: int = DEFAULT_MAX_TRACKS,
        max_messages_per_track: int = DEFAULT_MAX_MESSAGES_PER_TRACK,
        session_id: str | None = None,
        seed: int = config.DEFAULT_SEED,
    ) -> dict:
        """Start one replay session and return its descriptor."""
        if update_every < 1:
            raise ValueError("update_every must be at least 1")
        if max_tracks < 1:
            raise ValueError("max_tracks must be at least 1")
        selected = dict(list((tracks if tracks is not None else default_tracks()).items())[:max_tracks])
        if not selected:
            raise ValueError("no tracks to replay")
        session_id = session_id or f"rpl-{uuid.uuid4().hex[:10]}"

        state = _SessionState(session_id=session_id, tracks=selected, speed=float(speed),
                              update_every=int(update_every),
                              rng=np.random.default_rng(seed))
        state.source_rows = {identity: frame.iloc[:max_messages_per_track] for identity, frame in selected.items()}
        state.prefixes = {identity: [] for identity in selected}
        state.used_identities = set(selected)
        schedule = []
        for identity, frame in state.source_rows.items():
            schedule.extend((identity, position) for position in range(len(frame)))
        schedule.sort(key=lambda item: state.source_rows[item[0]]["timestamp"].iat[item[1]])
        state.schedule = schedule

        with database.session_scope() as session:
            session.add(models.ReplaySession(session_id=session_id, source="sample" if tracks is None else "custom",
                                             status="running", speed=float(speed)))
        state.task = asyncio.get_running_loop().create_task(self._run(state))
        self._sessions[session_id] = state
        return self.session_info(session_id)

    def stop(self, session_id: str) -> dict:
        state = self._require(session_id)
        state.stop_event.set()
        # the loop confirms asynchronously; the row reflects the stop immediately
        with database.session_scope() as session:
            row = session.query(models.ReplaySession).filter_by(session_id=session_id).one()
            if row.status == "running":
                row.status, row.stopped_utc = "stopped", models.utc_now_iso()
        return self.session_info(session_id)

    def pause(self, session_id: str) -> dict:
        """Freeze a running replay in place (resume with :meth:`resume`)."""
        state = self._require(session_id)
        if not self.is_running(session_id):
            raise RuntimeError(f"session {session_id} is not running")
        state.pause_event.set()
        self._set_status(session_id, "paused")
        return self.session_info(session_id)

    def resume(self, session_id: str) -> dict:
        state = self._require(session_id)
        if not state.pause_event.is_set():
            raise RuntimeError(f"session {session_id} is not paused")
        state.pause_event.clear()
        self._set_status(session_id, "running")
        return self.session_info(session_id)

    def set_speed(self, session_id: str, speed: float) -> dict:
        """Change the pacing multiplier of a live session."""
        state = self._require(session_id)
        if speed < 0:
            raise ValueError("speed must be non-negative")
        state.speed = float(speed)
        with database.session_scope() as session:
            session.query(models.ReplaySession).filter_by(session_id=session_id).one().speed = float(speed)
        return self.session_info(session_id)

    def _set_status(self, session_id: str, status: str) -> None:
        with database.session_scope() as session:
            session.query(models.ReplaySession).filter_by(session_id=session_id).one().status = status

    def list_sessions(self) -> list[dict]:
        """Every session of this process, newest first, with live statuses."""
        return [self.session_info(session_id) for session_id in reversed(list(self._sessions))]

    def latest_session(self) -> _SessionState | None:
        """The most recently started session, whether running or finished."""
        return self._sessions[next(reversed(self._sessions))] if self._sessions else None

    def prune_finished(self) -> None:
        """Forget sessions whose task has ended so they are never re-adopted."""
        for session_id, state in list(self._sessions.items()):
            if state.task is not None and state.task.done():
                self._sessions.pop(session_id, None)

    def session_info(self, session_id: str) -> dict | None:
        """A session's descriptor; its ``status`` reflects the live task.

        The stored row can outlive the task that wrote it (a restart leaves
        rows saying "running"), so a "running"/"paused" row is demoted to
        "stopped" whenever no live task backs it.
        """
        state = self._sessions.get(session_id)
        if state is None:
            return None
        with database.session_scope() as session:
            row = session.query(models.ReplaySession).filter_by(session_id=session_id).one()
            info = row.as_dict()
            if info["status"] in {"running", "paused"}:
                if state.pause_event.is_set() and self.is_running(session_id):
                    info["status"] = row.status = "paused"
                elif not self.is_running(session_id):
                    info["status"] = row.status = "stopped"
                    row.stopped_utc = row.stopped_utc or models.utc_now_iso()
                else:
                    info["status"] = row.status = "running"
        # the row only receives the counters when the session ends; while it
        # runs, report the live ones so callers never see zeros for live traffic
        if info["status"] in {"running", "paused"}:
            info["updates_sent"], info["alerts_raised"], info["attacks_injected"] = (
                state.updates_sent, state.alerts_raised, state.attacks_injected)
            info["speed"] = state.speed
        return info

    def status(self, session_id: str) -> str | None:
        info = self.session_info(session_id)
        return info["status"] if info else None

    def is_running(self, session_id: str) -> bool:
        state = self._sessions.get(session_id)
        return bool(state and not state.stop_event.is_set() and state.task and not state.task.done())

    def exists(self, session_id: str) -> bool:
        return session_id in self._sessions

    def _require(self, session_id: str) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            raise KeyError(session_id)
        return state

    # -- subscriptions -------------------------------------------------------

    def subscribe(self, session_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self._require(session_id).queues.add(queue)
        return queue

    def unsubscribe(self, session_id: str, queue: asyncio.Queue) -> None:
        state = self._sessions.get(session_id)
        if state:
            state.queues.discard(queue)

    def add_listener(self, session_id: str, listener) -> None:
        """In-process subscriber (the NiceGUI console): async or sync callable."""
        self._require(session_id).listeners.append(listener)

    def remove_listener(self, session_id: str | None, listener) -> None:
        """Detach a subscriber, e.g. when its browser client goes away."""
        state = self._sessions.get(session_id) if session_id else None
        if state is not None and listener in state.listeners:
            state.listeners.remove(listener)

    async def _broadcast(self, state: _SessionState, event: dict) -> None:
        for queue in list(state.queues):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass  # a slow consumer must not stall the replay
        for listener in list(state.listeners):
            try:
                result = listener(event)
            except Exception:  # a broken listener must not stall the replay either
                _log.exception("replay listener %r raised on %s", listener, event.get("type"))
                continue
            if inspect.iscoroutine(result):
                # scheduled rather than awaited: listener work never delays the stream
                task = asyncio.get_running_loop().create_task(result)
                task.add_done_callback(_log_task_error)

    # -- the replay loop ----------------------------------------------------

    async def _run(self, state: _SessionState) -> None:
        pending_points = state.pending_points
        # The schedule interleaves every aircraft by timestamp, so the pacing
        # reference is the wall clock at the *previous message*, not the
        # previous message's timestamp (which belongs to a different track).
        # Replay time advances with the merged stream: each message waits for
        # its recorded offset from the stream's first message, divided by speed.
        stream_start: pd.Timestamp | None = None
        wall_start: float | None = None
        try:
            with database.session_scope() as session:
                row = session.query(models.ReplaySession).filter_by(session_id=state.session_id).one()
                row.started_utc = models.utc_now_iso()
            for identity, position in state.schedule:
                if state.stop_event.is_set():
                    break
                while state.pause_event.is_set() and not state.stop_event.is_set():
                    await asyncio.sleep(0.05)
                if state.stop_event.is_set():
                    break
                message = state.source_rows[identity].iloc[[position]]
                state.prefixes.setdefault(identity, []).append(message)
                stamp = state.source_rows[identity]["timestamp"].iat[position]
                if state.speed > 0:
                    if stream_start is None:
                        stream_start, wall_start = stamp, time.perf_counter()
                    else:
                        # where the stream should be now vs. where it is
                        due = wall_start + (stamp - stream_start).total_seconds() / state.speed
                        lag = due - time.perf_counter()
                        if lag > MAX_STEP_WAIT:
                            # coverage gap: skip ahead of it, but keep the normal
                            # message spacing afterwards (no burst to catch up)
                            wall_start += lag - MAX_STEP_WAIT
                            lag = MAX_STEP_WAIT
                        elif lag < -MAX_STEP_WAIT:
                            # more than a gap behind (slow consumer or a speed
                            # change): re-anchor the schedule to now
                            wall_start += lag + MAX_STEP_WAIT
                        if lag > 0:
                            await asyncio.sleep(lag)
                received = len(state.prefixes[identity])
                if received % state.update_every:
                    continue
                await self._process_update(state, identity, pending_points)
            if not state.stop_event.is_set():
                for identity in [key for key, prefix in state.prefixes.items() if prefix]:
                    await self._process_update(state, identity, pending_points)
                await self._finish(state, "completed", pending_points)
            else:
                await self._finish(state, "stopped", pending_points)
        except asyncio.CancelledError:
            with state.write_lock:  # an API reader may be flushing the same buffer from its thread
                self._flush(pending_points)
            raise
        except Exception as error:  # keep the server alive; record the failure, with its trace
            _log.exception("replay session %s failed", state.session_id)
            await self._finish(state, "failed", pending_points, note=str(error))

    async def _process_update(self, state: _SessionState, identity: str, pending: list[models.TrackPoint]) -> None:
        prefix = pd.concat(state.prefixes[identity], ignore_index=True)
        verdict = await asyncio.to_thread(self.service.update, prefix)
        if verdict is None:
            return
        latest = prefix.iloc[-1]
        # A window is evidence about all its messages: the alert inherits the
        # strongest provenance inside it, not just the last row's tag. A
        # drift's jump back to the true track, for instance, fires on the
        # clean rows *after* the attack.
        window = prefix.tail(features.WindowConfig().window_size)
        window_sources = set(window["data_source"].astype("str")) - {config.DataSource.SIMULATED_CLEAN.value}
        data_source = str(latest["data_source"])
        if config.DataSource.SIMULATED_ATTACK.value in window_sources:
            data_source = config.DataSource.SIMULATED_ATTACK.value
        elif config.DataSource.ADVERSARIAL_PERTURBED.value in window_sources:
            data_source = config.DataSource.ADVERSARIAL_PERTURBED.value
        window_types = [value for value in window["attack_type"].astype("str") if value] if "attack_type" in window else []
        attack_type = str(latest.get("attack_type", "") or "") or (max(set(window_types), key=window_types.count) if window_types else "")
        point = models.TrackPoint(
            session_id=state.session_id, icao24=identity, timestamp=verdict.timestamp,
            latitude=float(latest["latitude"]), longitude=float(latest["longitude"]),
            altitude=_optional(latest, "altitude"), velocity=_optional(latest, "velocity"),
            heading=_optional(latest, "heading"), vertical_rate=_optional(latest, "vertical_rate"),
            risk_score=verdict.risk_score, confidence=verdict.confidence, severity=verdict.severity,
            attack_type=attack_type, data_source=data_source, is_alert=verdict.is_alert,
            ml_score=verdict.ml_score, physics_risk=verdict.physics_risk,
            physics_rules=",".join(verdict.physics_rules), cross_source=verdict.cross_source_score,
            family_confidence=verdict.family_confidence,
        )
        state.updates_sent += 1
        await self._broadcast(state, {
            "type": "track_update",
            "banner": config.SAFETY_BANNER,
            "session_id": state.session_id,
            "icao24": identity,
            "timestamp": verdict.timestamp,
            "latitude": point.latitude, "longitude": point.longitude,
            "altitude": point.altitude, "velocity": point.velocity, "heading": point.heading,
            "vertical_rate": point.vertical_rate,
            "risk_score": round(verdict.risk_score, 2),
            "confidence": round(verdict.confidence, 3),
            "severity": verdict.severity,
            "attack_type": verdict.attack_type or attack_type,
            "data_source": data_source,
            "latency_ms": round(verdict.latency_ms, 1),
        })

        if verdict.is_alert:
            drivers = await asyncio.to_thread(self.service.explain, prefix)
            alert = models.Alert(
                session_id=state.session_id, icao24=identity, timestamp=verdict.timestamp,
                risk_score=verdict.risk_score, confidence=verdict.confidence, severity=verdict.severity,
                attack_type=verdict.attack_type or attack_type, data_source=data_source,
                physics_violations_json=_json(list(verdict.physics_rules)),
                shap_drivers_json=_json(drivers),
            )
            state.alerts_raised += 1
            await self._broadcast(state, {
                "type": "alert", "banner": config.SAFETY_BANNER, "session_id": state.session_id,
                "icao24": identity, "timestamp": verdict.timestamp,
                "risk_score": round(verdict.risk_score, 2), "confidence": round(verdict.confidence, 3),
                "severity": verdict.severity, "attack_type": alert.attack_type,
                "data_source": data_source, "physics_violations": list(verdict.physics_rules),
                "shap_drivers": drivers,
            })
            with database.session_scope() as session:
                session.add(alert)

        with state.write_lock:
            pending.append(point)
            if len(pending) >= POINT_FLUSH_BATCH:
                self._flush(pending)

    async def _finish(self, state: _SessionState, status: str, pending: list[models.TrackPoint], note: str | None = None) -> None:
        # under the write lock like every other flush: a reader flushing the same buffer
        # at this moment would hand the same objects to a second session
        with state.write_lock:
            self._flush(pending)
        with database.session_scope() as session:
            row = session.query(models.ReplaySession).filter_by(session_id=state.session_id).one()
            row.status, row.stopped_utc = status, models.utc_now_iso()
            row.updates_sent, row.alerts_raised, row.attacks_injected = (
                state.updates_sent, state.alerts_raised, state.attacks_injected)
            if note:
                row.note = note
        await self._broadcast(state, {"type": "session", "banner": config.SAFETY_BANNER,
                                      "session_id": state.session_id, "status": status,
                                      "updates_sent": state.updates_sent, "alerts_raised": state.alerts_raised})

    def flush(self, session_id: str | None = None) -> None:
        """Write every pending track point of ``session_id`` (or of all sessions).

        Points are normally written in batches; a reader that needs the latest
        state — the inspector drawer — calls this first so it never sees a
        live aircraft as "no track points". Safe from API worker threads.
        """
        for identity, state in list(self._sessions.items()):
            if session_id is None or identity == session_id:
                with state.write_lock:
                    self._flush(state.pending_points)

    def _flush(self, pending: list[models.TrackPoint]) -> None:
        """Write and clear ``pending``; callers hold the session's ``write_lock``."""
        if not pending:
            return
        with database.session_scope() as session:
            session.add_all(pending)
        pending.clear()

    # -- live attack injection ------------------------------------------------

    def inject_attack(self, session_id: str, family: str, target: str | None = None, *, messages: int = 60) -> dict:
        """Inject one software attack into a live session; returns its description."""
        state = self._require(session_id)
        if family not in INJECTABLE_FAMILIES:
            raise ValueError(f"unknown family {family!r}; choose from {INJECTABLE_FAMILIES}")
        if not self.is_running(session_id):
            raise RuntimeError(f"session {session_id} is not running")
        handlers = {
            "ghost": self._inject_ghost,
            "drift": self._inject_drift,
            "replay": self._inject_replay,
            "icao_spoofing": self._inject_spoof,
            "pgd": self._inject_pgd,
        }
        return handlers[family](state, target, messages)

    def attackable(self, session_id: str) -> dict[str, int]:
        """Aircraft a live session can still target: ``{icao24: messages_remaining}``."""
        state = self._sessions.get(session_id)
        if state is None or not self.is_running(session_id):
            return {}
        return {
            identity: len(self._remaining(state, identity))
            for identity in state.source_rows
            if len(self._remaining(state, identity)) >= 2
        }

    def plan(self, session_id: str | None) -> dict[str, int]:
        """``{icao24: planned messages}`` of a session this process knows (else empty)."""
        state = self._sessions.get(session_id) if session_id else None
        return {identity: int(len(frame)) for identity, frame in state.source_rows.items()} if state else {}

    def _pick_victim(self, state: _SessionState, target: str | None, *, min_emitted: int = 0, min_remaining: int = 2) -> str:
        if target is not None:
            if target not in state.source_rows:
                raise KeyError(f"aircraft {target} is not part of this session")
            emitted, remaining = len(state.prefixes.get(target, [])), len(self._remaining(state, target))
            if emitted < min_emitted:
                raise RuntimeError(f"aircraft {target} has emitted {emitted} messages; {min_emitted} needed")
            if remaining < min_remaining:
                raise RuntimeError(f"aircraft {target} has no future messages left")
            return target
        candidates = [
            identity for identity, frame in state.source_rows.items()
            if len(self._remaining(state, identity)) >= max(min_remaining, 2)
            and len(state.prefixes.get(identity, [])) >= min_emitted
        ]
        if not candidates:
            raise RuntimeError(
                f"no aircraft with at least {min_emitted} messages emitted and {min_remaining} remaining")
        return str(state.rng.choice(np.asarray(candidates)))

    def _remaining(self, state: _SessionState, identity: str) -> pd.DataFrame:
        """The victim's messages not yet emitted (the attack rewrites the future)."""
        emitted = len(state.prefixes.get(identity, []))
        return state.source_rows[identity].iloc[emitted:]

    def _inject_ghost(self, state: _SessionState, target: str | None, messages: int) -> dict:
        victim = self._pick_victim(state, target)
        upcoming = self._remaining(state, victim)
        if len(upcoming) < 2:
            raise RuntimeError(f"aircraft {victim} has no future messages to shadow")
        shadow = upcoming.head(min(messages, len(upcoming))).copy()
        while (identity := f"{int(state.rng.integers(0x100000, 0xC00000)):06x}") in state.used_identities:
            continue
        state.used_identities.add(identity)
        bearing = float((float(shadow["heading"].iloc[0]) + state.rng.choice([-90.0, 90.0])) % 360.0)
        offset = float(state.rng.uniform(2000.0, 10000.0))
        lat, lon = geo.destination_point(float(shadow["latitude"].iloc[0]), float(shadow["longitude"].iloc[0]), bearing, offset)
        shadow["icao24"] = identity
        moved_lat, moved_lon = [lat], [lon]
        heading = shadow["heading"].ffill().bfill().to_numpy(dtype="float64")
        velocity = shadow["velocity"].ffill().bfill().to_numpy(dtype="float64")
        period = float(shadow["timestamp"].diff().dt.total_seconds().median() or 1.0)
        for position in range(len(shadow) - 1):
            lat, lon = geo.destination_point(lat, lon, heading[position], float(velocity[position]) * period)
            moved_lat.append(lat)
            moved_lon.append(lon)
        shadow["latitude"], shadow["longitude"] = moved_lat, moved_lon
        shadow["altitude"] = shadow["altitude"] + float(state.rng.uniform(150.0, 600.0))
        shadow["data_source"] = config.DataSource.SIMULATED_ATTACK.value
        shadow["attack_type"] = "ghost"
        state.source_rows[identity] = shadow.reset_index(drop=True)
        state.prefixes[identity] = []
        state.schedule.extend((identity, position) for position in range(len(shadow)))
        state.attacks_injected += 1
        return {"family": "ghost", "icao24": identity, "victim": victim, "messages": len(shadow)}

    def _inject_drift(self, state: _SessionState, target: str | None, messages: int) -> dict:
        victim = self._pick_victim(state, target, min_remaining=2)
        emitted = len(state.prefixes.get(victim, []))
        frame = state.source_rows[victim]
        span = min(messages, len(frame) - emitted)
        if span < 2:
            raise RuntimeError(f"aircraft {victim} has no future messages to drift")
        bearing, total = float(state.rng.uniform(0.0, 360.0)), float(state.rng.uniform(3000.0, 12000.0))
        # Rewritten on a private copy and swapped in with one assignment: the replay task
        # reads rows from this table on its own thread, and must never see a half-rewritten one.
        frame = frame.copy()
        positions = np.arange(emitted, emitted + span)
        displacement = total * (np.arange(1, span + 1) / span) ** 1.5
        moved = [geo.destination_point(float(frame["latitude"].iat[i]), float(frame["longitude"].iat[i]), bearing, float(step))
                 for i, step in zip(positions, displacement)]
        frame.iloc[positions, frame.columns.get_loc("latitude")] = [point[0] for point in moved]
        frame.iloc[positions, frame.columns.get_loc("longitude")] = [point[1] for point in moved]
        frame.loc[frame.index[positions], "data_source"] = config.DataSource.SIMULATED_ATTACK.value
        frame.loc[frame.index[positions], "attack_type"] = "drift"
        state.source_rows[victim] = frame
        state.attacks_injected += 1
        return {"family": "drift", "icao24": victim, "victim": victim, "messages": int(span), "total_drift_m": round(total, 1)}

    def _inject_replay(self, state: _SessionState, target: str | None, messages: int) -> dict:
        victim = self._pick_victim(state, target, min_remaining=2)
        emitted = len(state.prefixes.get(victim, []))
        if emitted < messages:
            raise RuntimeError(f"aircraft {victim} has too few past messages to replay")
        segment = state.source_rows[victim].iloc[emitted - messages:emitted].copy()
        tail = state.source_rows[victim]["timestamp"].iat[min(emitted, len(state.source_rows[victim]) - 1)]
        offsets = segment["timestamp"] - segment["timestamp"].iloc[0]
        segment["timestamp"] = tail + offsets
        segment["data_source"] = config.DataSource.SIMULATED_ATTACK.value
        segment["attack_type"] = "replay"
        original_length = len(state.source_rows[victim])
        state.source_rows[victim] = pd.concat([state.source_rows[victim], segment], ignore_index=True)
        state.schedule.extend((victim, position) for position in range(original_length, original_length + len(segment)))
        state.attacks_injected += 1
        return {"family": "replay", "icao24": victim, "victim": victim, "messages": len(segment)}

    def _inject_spoof(self, state: _SessionState, target: str | None, messages: int) -> dict:
        victim = self._pick_victim(state, target)
        others = sorted(set(state.source_rows) - {victim})
        if not others:
            raise RuntimeError("no donor identity available")
        donor = str(state.rng.choice(np.asarray(others)))
        upcoming = self._remaining(state, victim).head(messages)
        if len(upcoming) < 2:
            raise RuntimeError(f"aircraft {victim} has no future messages to spoof")
        injected = upcoming.copy()
        injected["icao24"] = donor
        injected["data_source"] = config.DataSource.SIMULATED_ATTACK.value
        injected["attack_type"] = "icao_spoofing"
        donor_frame = state.source_rows[donor]
        gap = float(state.rng.uniform(5.0, 30.0))
        donor_end = donor_frame["timestamp"].max()
        offsets = injected["timestamp"] - injected["timestamp"].iloc[0]
        injected["timestamp"] = donor_end + pd.to_timedelta(gap, unit="s") + offsets
        state.source_rows[donor] = pd.concat([donor_frame, injected], ignore_index=True)
        state.schedule.extend((donor, position) for position in range(len(donor_frame), len(state.source_rows[donor])))
        state.attacks_injected += 1
        return {"family": "icao_spoofing", "icao24": donor, "victim": victim, "donor": donor, "messages": len(injected)}

    def _inject_pgd(self, state: _SessionState, target: str | None, messages: int) -> dict:
        victim = self._pick_victim(state, target, min_remaining=2)
        emitted = len(state.prefixes.get(victim, []))
        frame = state.source_rows[victim]
        span = min(messages, len(frame) - emitted)
        if span < 2:
            raise RuntimeError(f"aircraft {victim} has no future messages to perturb")
        # The perturbation direction comes from the victim's recorded track,
        # independent of how far the replay has progressed.
        dataset = features.build_windows(frame)
        if len(dataset.tabular) == 0:
            raise RuntimeError(f"aircraft {victim} is too short for a window")
        window = self.service.scaler.transform_sequence(dataset.sequences[-1:])
        bounds = adversarial_lab.FeatureBounds.from_clean(window)
        adversarial = adversarial_lab.pgd(self.service.classifier, window, adversarial_lab.HARDENING_EPSILON, bounds, steps=5)
        direction = adversarial - window  # (1, messages, channels): standardised per channel

        channels = list(features.SEQUENCE_CHANNELS)
        velocity_channel, turn_channel, vertical_channel = channels.index("speed_mps"), channels.index("turn_rate_dps"), channels.index("vertical_rate_mps")
        scale = self.service.scaler.sequence.steps[1][1].scale_  # per-channel std of the training data
        positions = np.arange(emitted, emitted + span)
        velocity_shift = float(np.sign(direction[0, -1, velocity_channel])) * adversarial_lab.HARDENING_EPSILON * float(scale[velocity_channel])
        vertical_shift = float(np.sign(direction[0, -1, vertical_channel])) * adversarial_lab.HARDENING_EPSILON * float(scale[vertical_channel])
        turn_shift = float(np.sign(direction[0, -1, turn_channel])) * adversarial_lab.HARDENING_EPSILON * float(scale[turn_channel])

        # as for the drift: rewritten on a copy, then swapped in whole (see _inject_drift)
        frame = frame.copy()
        frame.loc[frame.index[positions], "velocity"] = frame["velocity"].iloc[positions] + velocity_shift
        frame.loc[frame.index[positions], "vertical_rate"] = frame["vertical_rate"].iloc[positions] + vertical_shift
        frame.loc[frame.index[positions], "heading"] = (frame["heading"].iloc[positions] + turn_shift) % 360.0
        frame.loc[frame.index[positions], "data_source"] = config.DataSource.ADVERSARIAL_PERTURBED.value
        frame.loc[frame.index[positions], "attack_type"] = "pgd"
        state.source_rows[victim] = frame
        state.attacks_injected += 1
        return {"family": "pgd", "icao24": victim, "victim": victim, "messages": int(span),
                "epsilon": adversarial_lab.HARDENING_EPSILON,
                "velocity_shift_mps": round(velocity_shift, 2), "vertical_shift_mps": round(vertical_shift, 2),
                "heading_shift_deg": round(turn_shift, 2)}

    def close(self) -> None:
        for state in self._sessions.values():
            state.stop_event.set()
            if state.task:
                state.task.cancel()


def _log_task_error(task: asyncio.Task) -> None:
    """Surface an exception from a scheduled listener (it would otherwise vanish)."""
    if not task.cancelled() and task.exception() is not None:
        _log.error("replay listener task failed", exc_info=task.exception())


def _optional(row: pd.Series, column: str) -> float | None:
    value = row[column]
    return None if pd.isna(value) else float(value)


def _json(payload) -> str:
    import json

    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        return value

    return json.dumps(convert(payload))
