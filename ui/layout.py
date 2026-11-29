"""Shared foundation of the SkyShield operator console: theme, banner, tabs, state.

The console is mounted onto the FastAPI app (``backend.main``) and lives in
the same process as the replay engine, which shapes how data flows:

1. **events** — :class:`backend.replay_manager.ReplayManager` hands every
   replay event to each client's listener (the same events the WebSocket
   stream carries). A listener only *folds* the event into the client's
   :class:`ConsoleState` and raises a dirty flag; it never touches an element,
   so the replay loop is never delayed by UI work.
2. **repaint** — a per-client timer notices the flag and runs the client's
   painters at a fixed cadence, however fast events arrive. Painters are plain
   functions that mutate existing elements and only redraw what changed,
   which is what keeps the map flicker-free.
3. **queries and commands** — an :class:`ApiClient` calls the mounted FastAPI
   routes in-process rather than over a socket.

Design tokens live in :data:`THEME` so every view paints from one palette.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from nicegui import ui

from ml_pipeline import config

log = logging.getLogger("skyshield.console")


def report(action: str, error: Exception) -> None:
    """Tell the operator an action failed, and tell the developer why.

    The notification alone once hid a broken import behind a dismissable
    toast; the exception is therefore logged with its traceback as well.
    """
    log.exception("%s failed", action)
    ui.notify(f"{action} failed: {error}", type="negative", position="bottom-right")


BANNER = config.SAFETY_BANNER
TITLE = "SkyShield Airspace Integrity Console"
SIMULATION_BADGE = "SOFTWARE SIMULATION ONLY"

#: Seconds between repaint passes while replay events arrive (about 8 per second).
PAINT_INTERVAL = 0.12
#: Longest trail and alert feed kept per client.
TRAIL_CAP = 400
ALERT_CAP = 500

#: One palette for every view: a radar-room dark theme with emerald / amber /
#: red risk coding and distinct provenance colours.
THEME: dict[str, Any] = {
    "bg": "#0b1220",            # page
    "panel": "#111a2e",         # cards
    "panel_alt": "#16213a",     # raised surfaces
    "border": "#22304d",
    "text": "#e6edf7",
    "muted": "#8b9bb4",
    "accent": "#38bdf8",        # sky / selection
    "normal": "#34d399",        # emerald
    "elevated": "#fbbf24",      # amber
    "high": "#f87171",          # red
    "critical": "#ef4444",
    "recorded": "#38bdf8",      # real_recorded
    "simulated": "#f472b6",     # simulated_attack
    "perturbed": "#c084fc",     # adversarial_perturbed
    "clean": "#64748b",         # simulated_clean / neutral
}

SEVERITY_COLOR = {"low": THEME["normal"], "medium": THEME["elevated"], "high": THEME["high"], "critical": THEME["critical"]}
SEVERITIES = ("critical", "high", "medium", "low")
PROVENANCE_COLOR = {
    "real_recorded": THEME["recorded"],
    "simulated_clean": THEME["clean"],
    "simulated_attack": THEME["simulated"],
    "adversarial_perturbed": THEME["perturbed"],
}
PROVENANCE_LABEL = {
    "real_recorded": "REAL",
    "simulated_clean": "SIM",
    "simulated_attack": "ATTACK",
    "adversarial_perturbed": "ADVERSARIAL",
}
PROVENANCE_TOOLTIP = {
    "real_recorded": "Captured from real airspace",
    "simulated_clean": "Benign synthetic flight",
    "simulated_attack": "Software-simulated attack",
    "adversarial_perturbed": "Adversarially perturbed sample",
}

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=THEME["text"], size=11), margin=dict(l=40, r=16, t=36, b=36),
    xaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"], linecolor=THEME["border"]),
    yaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"], linecolor=THEME["border"]),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

#: Risk bands: emerald for normal traffic, amber once elevated, red from 50.
RISK_BANDS: tuple[tuple[float, str], ...] = ((50.0, THEME["high"]), (25.0, THEME["elevated"]), (0.0, THEME["normal"]))


def risk_color(risk: float) -> str:
    """Colour of a 0-100 risk: emerald, amber, then red."""
    return next(colour for threshold, colour in RISK_BANDS if risk >= threshold)


def severity_of(risk: float) -> str:
    if risk >= 75:
        return "critical"
    if risk >= 50:
        return "high"
    if risk >= 25:
        return "medium"
    return "low"


def add_theme() -> None:
    """Global CSS for the radar-room look; applied once per client."""
    ui.add_head_html(
        f"""
        <style>
        :root {{ --sky-bg: {THEME['bg']}; --sky-panel: {THEME['panel']}; --sky-alt: {THEME['panel_alt']};
                 --sky-border: {THEME['border']}; --sky-text: {THEME['text']}; --sky-muted: {THEME['muted']};
                 --sky-accent: {THEME['accent']}; }}
        html, body, .q-page-container {{ background: var(--sky-bg) !important; color: var(--sky-text); }}
        .sky-panel {{ background: var(--sky-panel); border: 1px solid var(--sky-border); border-radius: 10px; }}
        .sky-panel-alt {{ background: var(--sky-alt); border: 1px solid var(--sky-border); border-radius: 8px; }}
        .sky-glow {{ box-shadow: 0 0 0 1px var(--sky-border), 0 8px 28px rgba(0,0,0,.35); }}
        .sky-tab {{ text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }}
        .sky-num {{ font-variant-numeric: tabular-nums; }}
        .sky-mono {{ font-family: ui-monospace, "Cascadia Mono", "JetBrains Mono", Consolas, monospace; }}
        .sky-banner {{ background: linear-gradient(90deg, #7f1d1d, #9a3412); color: #fff; }}
        .q-tab {{ color: var(--sky-muted); }}
        .q-tab--active {{ color: var(--sky-text); }}
        .q-tab--active .q-tab__indicator {{ background: var(--sky-accent); height: 3px; }}
        .q-drawer {{ background: var(--sky-panel) !important; color: var(--sky-text) !important; max-width: 92vw; }}
        .q-drawer .q-badge {{ font-size: 10px; }}
        /* the inspector is a non-modal slide-over: the backdrop Quasar gives a mobile-behaviour
           drawer would block the map and the controls while it is open */
        .q-drawer-container > .q-drawer__backdrop {{ pointer-events: none; background: transparent !important; }}
        .q-drawer .q-badge {{ font-size: 10px; }}
        /* the basemap is cosmetic: under the tiles sits a dark radar grid, so the map still
           reads as one when tiles are unavailable (offline, blocked CDN) */
        .leaflet-container {{ background: var(--sky-bg); outline: none;
            background-image: linear-gradient(rgba(56,189,248,.055) 1px, transparent 1px),
                              linear-gradient(90deg, rgba(56,189,248,.055) 1px, transparent 1px);
            background-size: 64px 64px; }}
        .leaflet-tile-pane img {{ filter: brightness(.86) contrast(1.08) saturate(.85); }}
        .leaflet-control-attribution {{ background: rgba(11,18,32,.8) !important; color: var(--sky-muted) !important; }}
        .leaflet-control-attribution a {{ color: var(--sky-muted) !important; }}
        .leaflet-control-zoom a {{ background: var(--sky-panel) !important; color: var(--sky-text) !important;
                                   border-color: var(--sky-border) !important; }}
        .leaflet-tooltip {{ background: var(--sky-panel); color: var(--sky-text); border-color: var(--sky-border); }}
        .leaflet-tooltip:before {{ display: none; }}
        /* aircraft: a heading-aware triangle inside a larger hit area; Leaflet moves the
           outer element with a CSS transform, so a transition makes the move glide */
        .leaflet-marker-icon.sky-aircraft {{ transition: transform .45s linear; will-change: transform; }}
        .sky-marker {{ position: relative; width: 28px; height: 28px; cursor: pointer; --sky-marker: {THEME['normal']}; }}
        .sky-marker-arrow {{ position: absolute; left: 7px; top: 5px; width: 0; height: 0;
                             border-left: 7px solid transparent; border-right: 7px solid transparent;
                             border-bottom: 18px solid var(--sky-marker); transform-origin: 7px 9px;
                             filter: drop-shadow(0 0 4px var(--sky-marker));
                             transition: transform .3s linear, border-bottom-color .3s; }}
        .sky-marker.sky-selected::after {{ content: ""; position: absolute; inset: 0; border-radius: 50%;
                                           border: 2px solid var(--sky-accent);
                                           animation: sky-ping 1.4s ease-out infinite; }}
        @keyframes sky-ping {{ 0% {{ transform: scale(.65); opacity: .95; }} 100% {{ transform: scale(1.5); opacity: 0; }} }}
        .sky-alert-row {{ border-left: 3px solid var(--sky-border); transition: background .15s; cursor: pointer; }}
        .sky-alert-row:hover {{ background: var(--sky-alt); }}
        .sky-alert-row.sky-selected {{ background: var(--sky-alt); }}
        .sky-clickable {{ cursor: pointer; }}
        .sky-clickable:hover {{ background: var(--sky-alt); }}
        .sky-fab {{ background: var(--sky-panel) !important; color: var(--sky-text) !important; border: 1px solid var(--sky-border); }}
        .sky-fab:hover {{ background: var(--sky-alt) !important; }}
        ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
        ::-webkit-scrollbar-thumb {{ background: var(--sky-border); border-radius: 4px; }}
        ::-webkit-scrollbar-track {{ background: transparent; }}
        </style>
        """
    )


def default_center() -> tuple[float, float]:
    """Where the sample traffic flies, for the map's opening view (a neutral point before that)."""
    from backend.replay_manager import cached_default_tracks

    tracks = cached_default_tracks()
    first = next(iter(tracks.values()), None) if tracks else None
    if first is None or not len(first):
        return (51.5, -0.1)
    middle = first.iloc[len(first) // 2]
    return (float(middle["latitude"]), float(middle["longitude"]))


def fixed_figure(figure) -> dict:
    """A plotly figure as the dict NiceGUI sends, with plotly's responsive resizing off.

    NiceGUI's plotly component resizes through a ResizeObserver that also fires
    when a chart is hidden or detached from the page (switching tabs detaches
    the inactive panel), and plotly then raises for an element that is not
    displayed. Charts therefore keep their measured size, and
    :func:`install_chart_resize` resizes the displayed ones when the window
    changes.
    """
    payload = figure.to_plotly_json()
    payload["config"] = {**(payload.get("config") or {}), "responsive": False}
    return payload


#: Resizes every displayed plotly chart (debounced) when the window changes.
#: Component instances are reached through NiceGUI's ``getElement``; their
#: ``Plotly`` is the bundled library.
RESIZE_CHARTS_JS = """
(() => {
  if (window.skyChartResize) return;
  window.skyChartResize = true;
  let pending = null;
  window.addEventListener('resize', () => {
    clearTimeout(pending);
    pending = setTimeout(() => {
      document.querySelectorAll('.js-plotly-plot').forEach(chart => {
        if (!chart.isConnected || chart.offsetWidth === 0 || chart.offsetHeight === 0) return;
        try {
          const component = getElement(parseInt(chart.id.slice(3)));
          if (component && component.Plotly) component.Plotly.Plots.resize(chart);
        } catch (error) { console.debug('chart resize skipped', error); }
      });
    }, 200);
  });
})();
"""


async def install_chart_resize() -> None:
    """Arm the window-resize handling for plotly charts (see :data:`RESIZE_CHARTS_JS`)."""
    ui.run_javascript(RESIZE_CHARTS_JS)


# ---------------------------------------------------------------------------
# Backend access
# ---------------------------------------------------------------------------


class ApiError(RuntimeError):
    """A route answered with an error status; ``detail`` is its message."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class ApiClient:
    """Calls the mounted FastAPI routes in-process (same event loop, no socket).

    ``app`` defaults to the running application; tests pass their own.
    """

    def __init__(self, app=None):
        self._app = app
        self._manager = None

    @property
    def manager(self):
        if self._manager is None:
            from backend.main import replay_manager_handle

            self._manager = replay_manager_handle(self._app)
        return self._manager

    async def call(self, method: str, path: str, payload: dict | None = None) -> dict:
        """Invoke a route and return its JSON body (:class:`ApiError` on 4xx/5xx)."""
        if self._app is None:
            from backend.main import app

            self._app = app
        body = json.dumps(payload).encode() if payload is not None else None
        response = await _dispatch(self._app, _Request(method, path, body))
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail_of(response))
        return _json_of(response)

    async def get(self, path: str) -> dict:
        return await self.call("GET", path)

    async def post(self, path: str, payload: dict) -> dict:
        return await self.call("POST", path, payload)


async def _dispatch(app, request):
    """Send one ASGI request through the app, bypassing the network."""
    scope = {
        "type": "http", "http_version": "1.1", "method": request.method, "path": request.path,
        "raw_path": request.path.encode(), "query_string": request.query.encode(), "root_path": "",
        "scheme": "http", "server": ("127.0.0.1", 80), "client": ("127.0.0.1", 1), "headers": [
            (b"host", b"127.0.0.1"), (b"content-type", b"application/json"),
            (b"content-length", str(len(request.body or b"")).encode()),
        ], "asgi": {"version": "3.0"}, "interface": "asgi3",
    }
    sent: list[dict] = []
    finished = asyncio.Event()
    served = False

    async def receive():
        # behave like a real peer: hand over the body once, then hold the line
        nonlocal served
        if not served:
            served = True
            return {"type": "http.request", "body": request.body or b"", "more_body": False}
        await finished.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            finished.set()

    try:
        await app(scope, receive, send)
    except Exception:
        # a route that raised: the app has already sent its 500 page, so deliver
        # that like a server would (and keep the traceback in the log)
        if not any(message["type"] == "http.response.start" for message in sent):
            raise
        log.exception("in-process %s %s failed", request.method, request.path)
    status = next(message["status"] for message in sent if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return _Response(status, body)


class _Request:
    def __init__(self, method: str, path: str, body: bytes | None):
        base, _, query = path.partition("?")
        self.method, self.path, self.query, self.body = method, base, query, body


class _Response:
    def __init__(self, status_code: int, body: bytes):
        self.status_code, self._body = status_code, body


def _detail_of(response: _Response) -> str:
    """The error message of a failed response, whatever rendered it."""
    try:
        detail = json.loads(response._body).get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) else f"HTTP {response.status_code}"


def _json_of(response: _Response) -> dict:
    return json.loads(response._body) if response._body else {}


# ---------------------------------------------------------------------------
# Per-client console state
# ---------------------------------------------------------------------------


@dataclass
class ConsoleState:
    """Everything one browser tab knows about its replay.

    ``aircraft`` maps icao24 to the latest event (or persisted verdict) of
    that aircraft; ``trails`` holds ``(lat, lon, risk)`` in arrival order.
    The ``dirty`` set and the revision counters tell painters what to redraw.
    """

    session_id: str | None = None
    status: str = "idle"
    speed: float = 20.0
    aircraft: dict[str, dict] = field(default_factory=dict)
    trails: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    alerts: list[dict] = field(default_factory=list)
    selected: str | None = None
    severity_filter: set[str] = field(default_factory=lambda: set(SEVERITY_COLOR))
    provenance_filter: set[str] = field(default_factory=lambda: set(PROVENANCE_COLOR))
    subscribed_session: str | None = None
    listener: Any = None
    """The listener currently attached to :attr:`subscribed_session` (or None)."""
    dirty: set[str] = field(default_factory=set)
    """Aircraft with new data since the last repaint."""
    alerts_revision: int = 0
    status_revision: int = 0
    selection_revision: int = 0
    updates_seen: int = 0

    def accept(self, event: dict) -> str | None:
        """Fold one replay event into the state; returns the event's type."""
        kind = event.get("type")
        if kind == "track_update":
            identity = str(event["icao24"])
            self.aircraft[identity] = event
            trail = self.trails.setdefault(identity, [])
            trail.append((float(event["latitude"]), float(event["longitude"]), float(event["risk_score"])))
            if len(trail) > TRAIL_CAP:
                del trail[: len(trail) - TRAIL_CAP]
            self.dirty.add(identity)
            self.updates_seen += 1
        elif kind == "alert":
            self.alerts.append(event)
            self.alerts.sort(key=lambda item: -float(item["risk_score"]))
            if len(self.alerts) > ALERT_CAP:
                self.alerts = self.alerts[:ALERT_CAP]
            self.alerts_revision += 1
        elif kind == "session":
            status = event.get("status")
            if status and status != self.status:
                self.status, self.status_revision = status, self.status_revision + 1
        return kind

    def select(self, identity: str | None) -> None:
        """Make ``identity`` the aircraft the inspector shows (None clears it)."""
        identity = identity.lower() if identity else None
        if identity != self.selected:
            self.selected = identity
            self.selection_revision += 1

    def reset(self) -> None:
        """Forget the current session's traffic (on reset, or when switching sessions)."""
        self.aircraft.clear()
        self.trails.clear()
        self.alerts.clear()
        self.dirty.clear()
        self.updates_seen = 0
        self.select(None)
        self.alerts_revision += 1

    def visible_alerts(self) -> list[dict]:
        return [
            alert for alert in self.alerts
            if severity_of(alert["risk_score"]) in self.severity_filter
            and alert.get("data_source") in self.provenance_filter
        ]


def get_state() -> ConsoleState:
    """The console state of the current client (created on first use)."""
    client = ui.context.client
    if not hasattr(client, "sky_state"):
        client.sky_state = ConsoleState()
        client.sky_refreshers = []
        client.sky_dirty = client.sky_dirty_action = False
    return client.sky_state


# ---------------------------------------------------------------------------
# Painters: what runs when something changed
# ---------------------------------------------------------------------------


def register_painter(paint) -> None:
    """Register a ``paint(reason)`` for this client.

    ``reason`` is ``"events"`` for a pass triggered by replay traffic,
    ``"action"`` after a user action (filter, reset, selection, ...) and
    ``"tab"`` when the visible tab changed. Painters must not block: fetch
    data in a task when needed.
    """
    client = ui.context.client
    get_state()  # makes sure the per-client registry exists
    client.sky_refreshers.append(paint)


def repaint(reason: str = "action") -> None:
    """Run every painter of the current client once; one broken painter never stops the others."""
    client, state = ui.context.client, get_state()
    for paint in list(client.sky_refreshers):
        try:
            paint(reason)
        except Exception:
            log.exception("console painter %s failed", getattr(paint, "__name__", paint))
    state.dirty.clear()


def request_repaint() -> None:
    """Repaint on the next timer tick instead of right now.

    Use this from an element's own event handler when the repaint may remove
    that element (clicking a table row rebuilds the table): element work after
    the removal would otherwise run in a deleted context.
    """
    ui.context.client.sky_dirty_action = True


def start_paint_loop() -> None:
    """Arm the client's repaint timer: it repaints at a fixed cadence while events arrive."""
    client = ui.context.client
    client.sky_dirty_action = False

    def tick() -> None:
        if client.sky_dirty_action:
            client.sky_dirty_action = client.sky_dirty = False
            repaint("action")
        elif client.sky_dirty:
            client.sky_dirty = False
            repaint("events")

    ui.timer(PAINT_INTERVAL, tick)


async def ensure_session(api: "ApiClient", state: ConsoleState, *, fresh: bool = False) -> dict:
    """Attach this client to a live replay session, starting one if needed.

    "Live" means the session's replay task is alive, not merely that its
    stored row says so: a finished or orphaned session must never be adopted,
    or Start would silently attach the console to a replay that emits nothing.
    With ``fresh`` a new session is always started (the Reset button).

    An adopted session is not a blank map: what it already replayed is loaded
    from the store first (see :func:`hydrate`).
    """
    from backend.replay_manager import cached_default_tracks, default_tracks

    manager = api.manager
    live = None if fresh else next(
        (item for item in manager.list_sessions() if manager.is_running(item["session_id"])), None)
    if live is None:
        if cached_default_tracks() is None:
            # the first replay of the process generates the sample dataset; keep
            # that off the event loop so the page stays responsive
            await asyncio.to_thread(default_tracks)
        live = manager.start(speed=state.speed, update_every=5, max_tracks=8, max_messages_per_track=400)
    if state.session_id != live["session_id"]:
        state.reset()
    state.session_id = live["session_id"]
    state.status = live["status"]
    state.speed = float(live["speed"])
    if state.subscribed_session != state.session_id:
        subscribe(manager, state, state.session_id)
    await hydrate(api, state)
    return live


async def hydrate(api: "ApiClient", state: ConsoleState) -> None:
    """Load what the session already replayed, so an adopted session opens with its history."""
    if not state.session_id:
        return
    session_id = state.session_id
    try:
        tracks = (await api.get(f"/api/v1/tracks?session_id={session_id}"))["tracks"]
        alerts = (await api.get(f"/api/v1/alerts?session_id={session_id}&limit={ALERT_CAP}"))["items"]
    except ApiError as error:
        log.warning("could not load the history of session %s: %s", session_id, error)
        return
    # events that arrived meanwhile are newer than this snapshot: they are kept
    for identity, payload in tracks.items():
        state.aircraft.setdefault(identity, payload["latest"])
        state.trails[identity] = [tuple(row) for row in payload["trail"]] + state.trails.get(identity, [])
        state.dirty.add(identity)
    known = {(alert.get("session_id"), alert.get("timestamp"), alert.get("icao24")) for alert in state.alerts}
    state.alerts[:0] = [
        alert for alert in alerts
        if (alert.get("session_id"), alert.get("timestamp"), alert.get("icao24")) not in known
    ]
    state.alerts.sort(key=lambda item: -float(item["risk_score"]))
    state.alerts_revision += 1


def subscribe(manager, state: ConsoleState, session_id: str) -> None:
    """Forward a session's replay events into this client's state.

    The listener runs on the replay loop's task, outside any element context.
    It therefore only folds the event and raises the client's dirty flag; the
    repaint timer does the element work (see :func:`start_paint_loop`).
    """
    unsubscribe(manager, state)
    client = ui.context.client

    async def listener(event: dict) -> None:
        try:
            state.accept(event)
        except Exception:
            log.exception("console dropped a malformed %s event", event.get("type"))
            return
        if not client.is_deleted:
            client.sky_dirty = True

    manager.add_listener(session_id, listener)
    state.listener, state.subscribed_session = listener, session_id
    client.on_delete(lambda _: unsubscribe(manager, state))


def unsubscribe(manager, state: ConsoleState) -> None:
    """Detach the client's listener (it would otherwise be called for every later event)."""
    if state.listener is not None:
        manager.remove_listener(state.subscribed_session, state.listener)
        state.listener, state.subscribed_session = None, None


# ---------------------------------------------------------------------------
# Page scaffolding
# ---------------------------------------------------------------------------


def header(state: ConsoleState) -> None:
    """The top bar: brand and the live replay status pill."""
    with ui.header().classes("bg-[#0b1220] border-b border-[#22304d] q-px-md q-py-none items-center").style("height: 54px"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.icon("shield").classes("text-sky-400 text-2xl")
            ui.label(TITLE).classes("text-subtitle1 font-bold tracking-wide")
        ui.space()
        pill = ui.badge(_status_text(state.status), color=_status_color(state.status)).props("outline")
        ui.context.client.sky_pill = pill

        def paint(_: str) -> None:
            update_status_pill(state)

        register_painter(paint)


def update_status_pill(state: ConsoleState) -> None:
    """Reflect ``state.status`` in the header pill (text and colour)."""
    pill = getattr(ui.context.client, "sky_pill", None)
    if pill is None:
        return
    text, colour = _status_text(state.status), _status_color(state.status)
    pill.set_text(text)
    if pill._props.get("color") != colour:  # noqa: SLF001  (Quasar prop, no public setter)
        pill._props["color"] = colour
        pill.update()


def _status_text(status: str) -> str:
    return {"running": "REPLAY RUNNING", "paused": "REPLAY PAUSED", "completed": "REPLAY COMPLETE",
            "stopped": "REPLAY STOPPED", "failed": "REPLAY FAILED"}.get(status, "NO REPLAY")


def _status_color(status: str) -> str:
    return {"running": "emerald", "paused": "amber", "completed": "sky", "stopped": "slate", "failed": "red"}.get(status, "slate")


def banner() -> None:
    """The persistent non-operational disclaimer; always on top of every view."""
    with ui.row().classes("sky-banner w-full items-center gap-2 no-wrap q-px-md").style("height: 30px"):
        ui.icon("warning_amber").classes("text-white text-sm")
        ui.label(BANNER).classes("text-white text-caption font-bold tracking-wide")
        ui.space()
        ui.badge(SIMULATION_BADGE, color="yellow-8", text_color="grey-10").props("outline dense")


def tabs() -> object:
    """The top navigation tabs."""
    with ui.tabs().classes("w-full bg-[#0b1220]") as element:
        ui.tab("monitor", label="Live Airspace Monitor", icon="radar").classes("sky-tab")
        ui.tab("inspector", label="Track & SHAP Inspector", icon="manage_search").classes("sky-tab")
        ui.tab("lab", label="Robustness Lab", icon="science").classes("sky-tab")
    return element
