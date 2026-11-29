"""Live Airspace Monitor: dark Leaflet radar map, replay controls, injector, alert feed.

Everything here updates *existing* elements — markers call Leaflet's
``setLatLng``, trails append a point, panels rewrite label text — so a replay
never rebuilds the page. That is what makes the view flicker-free. The map is
painted by :meth:`AirspaceMap.paint`, which runs on the client's repaint timer
(see :mod:`ui.layout`) and only touches the aircraft whose data changed.

Leaflet layers carry no per-layer events in NiceGUI 4.1, so marker clicks and
operator pans are caught by native listeners on the map container and reported
through NiceGUI's global event channel (``ui.on`` / ``emitEvent``).

Layout::

    +-------------------------------------------------------+---------------------+
    |  map (Leaflet, dark tiles)                            |  Live Alert Feed    |
    |   - aircraft markers (risk coloured, heading rotated) |   sorted by risk    |
    |   - trajectory trails (emerald / amber / red)         |   severity badges   |
    |   - provenance badges in tooltips                     |   filter toggles    |
    |  +-------------------------+  +---------------------+|                     |
    |  | Replay Controls (float) |  | Attack Injector     ||                     |
    |  +-------------------------+  +---------------------+|                     |
    +-------------------------------------------------------+---------------------+
"""

from __future__ import annotations

import json
import re

from nicegui import ui

from . import alert_drawer, layout

INJECTABLE = (
    ("ghost", "Ghost Aircraft", "o_trail", "A shadow aircraft appears on a parallel track under a fresh identity."),
    ("drift", "Position Drift", "timeline", "The victim's reported position walks away from its true track."),
    ("replay", "Replay", "replay", "An earlier segment of the victim's track is re-emitted later in time."),
    ("icao_spoofing", "ICAO Spoof", "fingerprint", "The victim's path continues under a donor aircraft's identity."),
    ("pgd", "PGD Adversarial", "shutter_speed", "Reported speed, track and vertical rate are perturbed to evade the detector."),
)
INJECTABLE_LABELS = {key: label for key, label, _, _ in INJECTABLE}
INJECTABLE_DESCRIPTIONS = {key: description for key, _, _, description in INJECTABLE}

#: How many messages an injected attack spans. The operator picks one; a short
#: drift displaces the reported track steeply and trips the physics rules within
#: seconds, while a long one ramps slowly and exercises the learned detectors.
SHORT_ATTACK = 12
DURATIONS = {SHORT_ATTACK: "Short · 12", 30: "Medium · 30", 80: "Long · 80"}

#: Name of the global client-to-server event carrying a clicked marker's icao24.
MARKER_CLICK_EVENT = "sky-marker-click"
#: Name of the global event raised when the operator pans or zooms the map.
MAP_INTERACT_EVENT = "sky-map-interact"

#: Key-free dark basemap: Esri's World Dark Gray Canvas (land and water shading) with its
#: label overlay. ``{z}/{y}/{x}`` is this server's tile order (note the y before x).
DARK_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
DARK_LABELS = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
TILE_ATTRIBUTION = ("Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ. Sources: Esri, HERE, Garmin, USGS, Intermap, "
                    "iPC, NRCAN, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community")

#: Automatic framing widens the picture for new aircraft only while all traffic
#: fits into a box of this size in degrees; beyond it (another region) the view
#: stays and the HUD reports the aircraft as off-view.
FRAME_LIMIT = 6.0
#: Map pixels kept clear when framing: the floating panels sit top-left and top-right.
FRAME_PADDING_LEFT = [400, 80]
FRAME_PADDING_RIGHT = [390, 60]

#: The aircraft icon: a heading-aware triangle (``.sky-marker-arrow``) inside a
#: larger hit area. Evaluated on the client because the method name is prefixed
#: with ":" (NiceGUI evaluates every argument of such a call as a JavaScript
#: expression; see nicegui/elements/leaflet/leaflet.js, ``run_layer_method``).
#: The JS object braces are doubled so str.format leaves them alone.
MARKER_ICON_JS = (
    "L.divIcon({{html: `<div data-sky-marker={identity} class=\"sky-marker\">"
    "<div class=\"sky-marker-arrow\"></div></div>`, "
    "className: 'sky-aircraft', iconSize: [28, 28], iconAnchor: [14, 14]}})"
)

#: Applies heading, risk colour and selection to existing marker elements in one
#: round trip, so an update never recreates a marker's DOM node.
RESTYLE_JS = """
(() => {{
  for (const [identity, angle, colour, selected] of {changes}) {{
    const marker = document.querySelector('[data-sky-marker="' + identity + '"]');
    if (!marker) continue;
    marker.style.setProperty('--sky-marker', colour);
    const arrow = marker.firstElementChild;
    if (arrow) arrow.style.transform = 'rotate(' + angle + 'deg)';
    marker.classList.toggle('sky-selected', selected === true);
  }}
}})();
"""

_IDENTITY = re.compile(r"[0-9a-f]{6}")


def identity_of(args) -> str | None:
    """The icao24 carried by a marker-click event, or None when it is not one.

    NiceGUI unwraps a single event argument, so ``args`` is the string itself
    (``"41a992"``) — not a list with one element. A list is accepted anyway.
    """
    if isinstance(args, (list, tuple)):
        args = args[0] if args else None
    if not isinstance(args, str):
        return None
    candidate = args.strip().lower()
    return candidate if _IDENTITY.fullmatch(candidate) else None


def set_enabled(element, enabled: bool) -> None:
    """Enable or disable a control, only when its state changes (each change is a message)."""
    # wants enabling while disabled, or the reverse; anything else is already true
    if enabled == bool(element._props.get("disable")):  # noqa: SLF001  (Quasar prop, no public getter)
        element.enable() if enabled else element.disable()


class AirspaceMap:
    """The Leaflet map and the per-aircraft layers it keeps in sync with the state."""

    def __init__(self, state: layout.ConsoleState, on_select):
        self.state = state
        self.on_select = on_select
        self.tabs = None  # set by the page: tells the map whether it is on screen
        self.markers: dict[str, object] = {}
        self.trail_layers: dict[str, dict[str, object]] = {}
        self.trail_count: dict[str, int] = {}
        self.trail_ends: dict[str, dict[str, tuple[float, float]]] = {}
        self.painted: dict[str, dict] = {}
        self.user_moved = False
        self._view_box: tuple[float, float, float, float] | None = None
        """The picture last framed: (south, north, west, east)."""
        self._frame_all = False

        with ui.element("div").classes("w-full relative").style("height: 100%; min-height: 420px"):
            self.map = ui.leaflet(
                center=layout.default_center(), zoom=6,
                options={"zoomControl": False, "worldCopyJump": True, "minZoom": 3},
            ).classes("w-full").style("height: 100%; min-height: 420px")
            # NiceGUI gives every map a bright OpenStreetMap layer. Drop it before the map
            # initialises, so not one OSM tile is requested and the first paint is already dark.
            self.map.clear_layers()
            with self.map:
                self.map.tile_layer(url_template=DARK_TILES, options={"attribution": TILE_ATTRIBUTION, "maxZoom": 16})
                self.map.tile_layer(url_template=DARK_LABELS, options={"maxZoom": 16, "opacity": 0.9})
            self.hud = ui.label("").classes(
                "absolute top-3 left-1/2 -translate-x-1/2 text-[10px] tracking-widest sky-mono text-[#8b9bb4] "
                "bg-black/50 px-3 py-1 rounded"
            ).style("pointer-events: none; z-index: 500; white-space: nowrap")
            with ui.element("div").classes(
                    "absolute bottom-2 left-2 flex items-center gap-1 bg-black/50 px-2 py-1 rounded").style("z-index: 500; pointer-events: none"):
                ui.label("PROVENANCE").classes("text-[9px] tracking-widest text-[#8b9bb4] font-bold q-mr-xs")
                for key, colour in layout.PROVENANCE_COLOR.items():
                    ui.badge(layout.PROVENANCE_LABEL[key], color=colour, text_color="black").props("outline dense")
            with ui.element("div").classes("absolute bottom-2 right-2 flex flex-col items-center gap-1").style("z-index: 600"):
                for icon, delta, tip in (("add", 1, "Zoom in"), ("remove", -1, "Zoom out")):
                    ui.button(icon=icon, on_click=lambda _, delta=delta: self.zoom_by(delta)).props("flat dense round").classes(
                        "sky-fab").tooltip(tip)
                ui.button(icon="fit_screen", on_click=self.fit_to_traffic).props("flat dense round").classes(
                    "sky-fab").tooltip("Fit the view to the traffic")

        ui.on(MARKER_CLICK_EVENT, self._on_marker_click)
        ui.on(MAP_INTERACT_EVENT, self._on_map_interact)
        ui.timer(0.1, self._install_dom_listeners, once=True)

    # -- start-up -------------------------------------------------------------

    async def _install_dom_listeners(self) -> None:
        """Attach the delegated marker-click and operator-pan listeners once the map is in the DOM."""
        await self.map.initialized()
        ui.run_javascript(f"""
            (() => {{
              const container = document.getElementById('ng-{self.map.id}');
              if (!container || container.dataset.skyWired) return;
              container.dataset.skyWired = "1";
              const markerOf = (e) => (e.target && e.target.closest ? e.target.closest('[data-sky-marker]') : null);
              container.addEventListener('click', (e) => {{
                const marker = markerOf(e);
                if (marker) emitEvent("{MARKER_CLICK_EVENT}", marker.getAttribute('data-sky-marker'));
              }});
              // a press on the map itself (not on a marker) or a wheel scroll is the operator taking the view
              container.addEventListener('pointerdown', (e) => {{ if (!markerOf(e)) emitEvent("{MAP_INTERACT_EVENT}"); }});
              container.addEventListener('wheel', () => emitEvent("{MAP_INTERACT_EVENT}"), {{ passive: true }});
            }})();
        """)

    # -- events from the browser ---------------------------------------------

    def _on_marker_click(self, event) -> None:
        """Open the inspector for the clicked aircraft."""
        identity = identity_of(getattr(event, "args", None))
        if identity is None:
            layout.log.warning("marker click without a valid icao24: %r", getattr(event, "args", None))
            return
        self.on_select(identity)

    def _on_map_interact(self, _event) -> None:
        """The operator moved the view: stop re-framing it for them."""
        self.user_moved = True

    def zoom_by(self, delta: int) -> None:
        """Zoom one level in (``+1``) or out (``-1``)."""
        self.user_moved = True
        self.map.zoom = max(3, int(self.map._props["zoom"]) + delta)  # noqa: SLF001  (the client's last reported zoom)

    def fit_to_traffic(self) -> None:
        """Frame every aircraft now (however far apart), and resume automatic framing."""
        self.user_moved = False
        self._view_box, self._frame_all = None, True
        self.paint("action")
        self._frame_all = False

    # -- painting -------------------------------------------------------------

    def on_screen(self) -> bool:
        """Whether the monitor tab is the visible one (hidden panels are detached from the DOM)."""
        return self.tabs is None or self.tabs.value == "monitor"

    def paint(self, reason: str) -> None:
        """Bring markers, trails and the HUD in line with the state; only what changed is sent.

        ``reason == "events"`` repaints the aircraft that received data since
        the last pass; any other reason is a full pass (user action, tab switch).
        """
        state = self.state
        only_dirty = reason == "events"
        for identity in [key for key in self.markers if key not in state.aircraft]:
            self._remove(identity)

        restyle: list[list] = []
        for identity, event in state.aircraft.items():
            selected = identity == state.selected
            if only_dirty and identity not in state.dirty and identity in self.markers and not selected:
                continue
            latitude, longitude = float(event["latitude"]), float(event["longitude"])
            risk = float(event["risk_score"])
            heading = float(event.get("heading") or 0.0)
            colour = layout.risk_color(risk)
            tooltip = _tooltip(event, colour, selected)
            if identity not in self.markers:
                self._create_marker(identity, latitude, longitude, tooltip)
                restyle.append([identity, heading, colour, selected])
            else:
                marker, before = self.markers[identity], self.painted[identity]
                if (before["latitude"], before["longitude"]) != (latitude, longitude):
                    marker.move(latitude, longitude)
                if (before["heading"], before["colour"], before["selected"]) != (heading, colour, selected):
                    restyle.append([identity, heading, colour, selected])
                if before["tooltip"] != tooltip:
                    marker.run_method("setTooltipContent", tooltip)
            self.painted[identity] = {
                "latitude": latitude, "longitude": longitude, "heading": heading,
                "colour": colour, "selected": selected, "tooltip": tooltip,
            }
            self._sync_trail(identity)

        if restyle and self.on_screen():
            ui.run_javascript(RESTYLE_JS.format(changes=json.dumps(restyle)))
        self._fit()  # before the HUD, which reports what the framing left outside
        self._hud()
        if reason == "tab" and self.on_screen():
            # the container was detached while hidden: Leaflet must re-measure it
            self.map.run_map_method("invalidateSize")

    def clear(self) -> None:
        """Remove every marker and trail and frame the next traffic again (on reset)."""
        for identity in list(self.markers):
            self._remove(identity)
        self._view_box = None
        self.user_moved = False

    def _create_marker(self, identity: str, latitude: float, longitude: float, tooltip: str) -> None:
        with self.map:
            marker = self.map.marker(latlng=(latitude, longitude), options={"interactive": True})
        marker.run_method(":setIcon", MARKER_ICON_JS.format(identity=json.dumps(identity)))
        marker.run_method("bindTooltip", tooltip, {"direction": "top", "className": "sky-mono", "opacity": 1.0})
        self.markers[identity] = marker
        self.trail_layers[identity], self.trail_ends[identity] = {}, {}
        self.trail_count[identity] = 0

    def _remove(self, identity: str) -> None:
        self.map.remove_layer(self.markers.pop(identity))
        for layer in self.trail_layers.pop(identity, {}).values():
            self.map.remove_layer(layer)
        self.trail_ends.pop(identity, None)
        self.trail_count.pop(identity, None)
        self.painted.pop(identity, None)

    def _sync_trail(self, identity: str) -> None:
        """Append the trail points received since the last pass to their risk band's polyline.

        Each risk band owns one polyline per aircraft, so a trail changes colour
        along its length exactly where the risk did. A segment takes the colour
        of its newer point; when the band changes, the new band's polyline
        starts at the previous point so the line stays continuous.
        """
        points = self.state.trails.get(identity, [])
        if self.trail_count[identity] and len(points) >= layout.TRAIL_CAP:
            # the trail is capped and lost its oldest points: redraw it as a whole
            for layer in self.trail_layers[identity].values():
                layer.run_method("setLatLngs", [])
            self.trail_ends[identity], self.trail_count[identity] = {}, 0
        layers, ends = self.trail_layers[identity], self.trail_ends[identity]
        for index in range(self.trail_count[identity], len(points)):
            latitude, longitude, risk = points[index]
            band = layout.risk_color(risk)
            previous = list(points[index - 1][:2]) if index else None
            layer = layers.get(band)
            if layer is None:
                with self.map:
                    layer = layers[band] = self.map.generic_layer(
                        name="polyline",
                        args=[[point for point in (previous, [latitude, longitude]) if point is not None],
                              {"color": band, "weight": 2, "opacity": 0.85}],
                    )
            else:
                if previous is not None and ends.get(band) != tuple(previous):
                    layer.run_method("addLatLng", previous)
                layer.run_method("addLatLng", [latitude, longitude])
            ends[band] = (latitude, longitude)
        self.trail_count[identity] = len(points)

    def _hud(self) -> None:
        state = self.state
        off_view = sum(1 for identity in state.aircraft if not self._in_view(identity)) if self._view_box else 0
        self.hud.set_text(
            f"TRACKS {len(state.aircraft)}{' · ' + str(off_view) + ' OFF-VIEW' if off_view else ''}   "
            f"ALERTS {len(state.alerts)}   REPLAY {state.status.upper()}"
        )

    def _traffic_box(self, identities) -> tuple[float, float, float, float]:
        """(south, north, west, east) over the trails and latest positions of ``identities``."""
        state = self.state
        latitudes, longitudes = [], []
        for identity in identities:
            latest = state.aircraft[identity]
            trail = state.trails.get(identity) or [(float(latest["latitude"]), float(latest["longitude"]), 0.0)]
            for latitude, longitude, _ in trail[:: max(1, len(trail) // 12)]:
                latitudes.append(latitude)
                longitudes.append(longitude)
        return min(latitudes), max(latitudes), min(longitudes), max(longitudes)

    def _in_view(self, identity: str) -> bool:
        """Whether an aircraft lies inside the framed picture (with a margin)."""
        if self._view_box is None:
            return True
        south, north, west, east = self._view_box
        latitude = float(self.state.aircraft[identity]["latitude"])
        longitude = float(self.state.aircraft[identity]["longitude"])
        margin = 0.15 * max(north - south, east - west)
        return south - margin <= latitude <= north + margin and west - margin <= longitude <= east + margin

    def _frame(self, box: tuple[float, float, float, float]) -> None:
        """Fit ``box`` into the part of the map the floating panels leave free."""
        south, north, west, east = box
        # a little airspace around the outermost aircraft; never zoom in too far
        half_height = max((north - south) / 2, 0.25)
        half_width = max((east - west) / 2, 0.25)
        centre = ((south + north) / 2, (west + east) / 2)
        self.map.run_map_method(
            "fitBounds",
            [[centre[0] - half_height, centre[1] - half_width], [centre[0] + half_height, centre[1] + half_width]],
            {"paddingTopLeft": FRAME_PADDING_LEFT, "paddingBottomRight": FRAME_PADDING_RIGHT, "maxZoom": 8, "animate": False},
        )
        # the integer zoom level usually shows more than the box; keep a generous view estimate
        self._view_box = (centre[0] - 2.2 * half_height, centre[0] + 2.2 * half_height,
                          centre[1] - 2.2 * half_width, centre[1] + 2.2 * half_width)

    def _fit(self) -> None:
        """Frame the traffic — until the operator moves the view.

        The first traffic is framed closely. Aircraft that appear nearby widen
        the picture; one that appears far away (another region) leaves the view
        alone — zooming out to a world map would turn every marker into a speck —
        and the HUD reports it as off-view until the fit button frames all.
        """
        state = self.state
        if self.user_moved or not state.aircraft:
            return
        box = self._traffic_box(state.aircraft)
        if self._frame_all or self._view_box is None:
            self._frame(box)
        elif not all(self._in_view(identity) for identity in state.aircraft):
            south, north, west, east = self._view_box
            widened = (min(south, box[0]), max(north, box[1]), min(west, box[2]), max(east, box[3]))
            if max(widened[1] - widened[0], widened[3] - widened[2]) <= FRAME_LIMIT:
                self._frame(widened)


def _tooltip(event: dict, colour: str, selected: bool = False) -> str:
    """The marker tooltip: identity, risk, kinematics and the provenance badge."""
    provenance = event.get("data_source", "simulated_clean")
    label = layout.PROVENANCE_LABEL.get(provenance, provenance.upper())
    provenance_colour = layout.PROVENANCE_COLOR.get(provenance, layout.THEME["muted"])
    attack = f" · {event['attack_type'].replace('_', ' ').upper()}" if event.get("attack_type") else ""
    hint = "shown in inspector" if selected else "click to inspect"
    risk = float(event["risk_score"])
    return (
        f"<div class='sky-mono' style='min-width:180px'>"
        f"<div style='font-weight:700;font-size:13px'>{str(event['icao24']).upper()}</div>"
        f"<div style='color:{colour}'>RISK {risk:.0f} · {layout.severity_of(risk).upper()}{attack}</div>"
        f"<div>ALT {event.get('altitude') or 0:,.0f} m · GS {event.get('velocity') or 0:,.0f} m/s · "
        f"HDG {float(event.get('heading') or 0):.0f}°</div>"
        f"<div style='margin-top:3px'>"
        f"<span style='background:{provenance_colour};color:#000;padding:0 5px;"
        f"border-radius:3px;font-size:10px;font-weight:700'>{label}</span>"
        f" <span style='color:{layout.THEME['muted']};font-size:10px'>{layout.PROVENANCE_TOOLTIP.get(provenance, '')}</span></div>"
        f"<div style='color:{layout.THEME['muted']};font-size:10px'>conf {float(event.get('confidence') or 0):.2f} · "
        f"{float(event.get('latency_ms') or 0):.0f} ms · {hint}</div>"
        f"</div>"
    )


def open_inspector(state: layout.ConsoleState, identity: str) -> None:
    """Select an aircraft and show it in the inspector drawer."""
    state.select(identity)
    alert_drawer.open(state)
    # deferred: this often runs from a table row's own click, and the repaint rebuilds that table
    layout.request_repaint()


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def replay_controls(state: layout.ConsoleState, api: layout.ApiClient, on_reset):
    """Floating Start / Pause / Reset / speed card; returns the Start action."""
    with ui.card().classes("sky-panel-alt sky-glow absolute top-3 left-3 q-pa-sm").style("z-index: 600; width: 390px").props("dense"):
        ui.label("REPLAY CONTROLS").classes("text-[10px] tracking-widest text-[#8b9bb4] font-bold")
        with ui.row().classes("items-center gap-1 no-wrap q-mt-xs w-full"):
            start = ui.button("Start", icon="play_arrow").props("dense unelevated color=emerald")
            pause = ui.button("Pause", icon="pause").props("dense unelevated color=amber")
            reset = ui.button("Reset", icon="restart_alt").props("dense unelevated color=red")
            ui.space()
            speed = ui.select({1: "1×", 5: "5×", 20: "20×", 60: "60×", 200: "200×"}, value=state.speed, label="Speed").props(
                "dense dark outlined").classes("w-28")
        session_line = ui.label("").classes("text-caption text-[#8b9bb4]")
        status_line = ui.label("").classes("text-caption text-[#8b9bb4]")

    async def do_start():
        try:
            manager = api.manager
            if state.session_id and manager.is_running(state.session_id):
                if state.status == "paused":
                    state.status = (await api.post("/api/v1/replay/resume", {"session_id": state.session_id}))["status"]
                    ui.notify("Replay resumed", type="positive", position="bottom-right")
                else:
                    ui.notify("Replay is already running", type="info", position="bottom-right")
            else:
                await layout.ensure_session(api, state)
                ui.notify("Replay running", type="positive", position="bottom-right")
        except Exception as error:
            layout.report("Start", error)
        layout.repaint("action")

    async def do_pause():
        if not state.session_id:
            ui.notify("Start a replay first", type="warning", position="bottom-right")
            return
        try:
            if state.status == "paused":
                state.status = (await api.post("/api/v1/replay/resume", {"session_id": state.session_id}))["status"]
                ui.notify("Replay resumed", type="positive", position="bottom-right")
            elif state.status == "running":
                state.status = (await api.post("/api/v1/replay/pause", {"session_id": state.session_id}))["status"]
                ui.notify("Replay paused", type="warning", position="bottom-right")
            else:
                ui.notify("This replay has ended — Start runs a new one", type="info", position="bottom-right")
        except Exception as error:
            layout.report("Pause", error)
        layout.repaint("action")

    async def do_reset():
        try:
            manager = api.manager
            if state.session_id and manager.is_running(state.session_id):
                manager.stop(state.session_id)
            state.speed = float(speed.value)
            await layout.ensure_session(api, state, fresh=True)
            on_reset()
            ui.notify("Replay reset", type="info", position="bottom-right")
        except Exception as error:
            layout.report("Reset", error)
        layout.repaint("action")

    async def do_speed(value):
        state.speed = float(value)
        if state.session_id:
            try:
                await api.post("/api/v1/replay/speed", {"session_id": state.session_id, "speed": state.speed})
            except Exception as error:
                layout.report("Speed change", error)
        layout.repaint("action")

    start.on("click", do_start)
    pause.on("click", do_pause)
    reset.on("click", do_reset)
    # the value-change API, not a generic `.on("value-change")`: NiceGUI has no such native
    # event, and a listener registered that way never fires in a browser
    speed.on_value_change(lambda e: do_speed(e.value))

    def paint(_: str) -> None:
        running, paused = state.status == "running", state.status == "paused"
        set_enabled(start, not running)
        set_enabled(pause, running)
        set_enabled(reset, state.session_id is not None)
        _set_label(start, "Resume" if paused else "Start", "play_arrow")
        session_line.set_text(f"session {state.session_id or '—'}")
        status_line.set_text(f"{len(state.aircraft)} tracks · {len(state.alerts)} alerts · {state.updates_seen} updates")

    layout.register_painter(paint)
    paint("action")
    return do_start


def _set_label(button, text: str, icon: str) -> None:
    """Change a button's caption and icon only when they differ (each change is a message)."""
    if button._props.get("label") != text or button._props.get("icon") != icon:  # noqa: SLF001  (Quasar props)
        button._props["label"], button._props["icon"] = text, icon
        button.update()


def attack_injector(state: layout.ConsoleState, api: layout.ApiClient) -> None:
    """The Live Demo Attack Injector: pick an aircraft, fire a family, watch the map."""
    with ui.card().classes("sky-panel-alt sky-glow absolute top-3 right-3 q-pa-sm").style("z-index: 600; width: 350px").props("dense"):
        with ui.row().classes("items-center no-wrap gap-1"):
            ui.icon("bolt").classes("text-amber-400")
            ui.label("LIVE DEMO ATTACK INJECTOR").classes("text-[10px] tracking-widest text-[#8b9bb4] font-bold")
        ui.label("Software simulation only — no radio transmission.").classes("text-[10px] text-[#8b9bb4]")
        target = ui.select({}, label="Target aircraft", with_input=True).props("dense dark outlined").classes("w-full q-mt-xs")
        with ui.row().classes("w-full no-wrap gap-2"):
            family = ui.select(INJECTABLE_LABELS, value="drift", label="Attack family").props("dense dark outlined").classes("flex-1")
            duration = ui.select(DURATIONS, value=SHORT_ATTACK, label="Duration").props("dense dark outlined").classes("w-36")
        description = ui.label("").classes("text-[11px] text-[#8b9bb4]")
        hint = ui.label("").classes("text-[10px] text-[#8b9bb4]")
        fire = ui.button("Inject attack", icon="podcasts").props("dense unelevated color=red").classes("w-full q-mt-xs")

    family.on_value_change(lambda e: description.set_text(INJECTABLE_DESCRIPTIONS.get(e.value, "")))
    description.set_text(INJECTABLE_DESCRIPTIONS[family.value])

    def _messages(victim: str) -> int:
        """The requested span, capped by what the victim can still take."""
        manager = api.manager
        remaining = manager.attackable(state.session_id).get(victim, 0)
        messages = min(int(duration.value), remaining)
        if family.value == "replay":  # re-emits messages the victim has already sent
            messages = min(messages, max(manager.plan(state.session_id).get(victim, 0) - remaining, 0))
        return messages

    async def do_fire():
        if not state.session_id or not target.value:
            ui.notify("Pick a target aircraft", type="warning", position="bottom-right")
            return
        messages = _messages(target.value)
        if messages < 2:
            ui.notify("That aircraft has too few messages left (or sent) for this attack", type="warning", position="bottom-right")
            return
        try:
            result = await api.post("/api/v1/simulate/attack", {
                "session_id": state.session_id, "family": family.value, "target": target.value, "messages": messages,
            })
            attack = result["attack"]
            ui.notify(f"{INJECTABLE_LABELS[family.value]} injected into {str(attack['victim']).upper()} · {attack['messages']} messages",
                      type="warning", position="bottom-right")
        except Exception as error:
            layout.report("Injection", error)

    fire.on("click", do_fire)

    def paint(_: str) -> None:
        # Only aircraft that still have replayed messages ahead can be attacked;
        # offering a finished track would only yield a rejection.
        remaining = api.manager.attackable(state.session_id) if state.session_id else {}
        options = {
            identity: f"{identity.upper()} · risk {float(event['risk_score']):.0f} · {remaining[identity]} msgs left"
            for identity, event in sorted(state.aircraft.items()) if identity in remaining
        }
        if list(target.options) != list(options):  # never re-render the list while the choices are unchanged
            target.options = options
            if target.value not in options:
                target.value = next(iter(options), None)
        set_enabled(fire, bool(target.value))
        hint.set_text(
            "Start a replay, then pick a live target." if not state.session_id
            else "" if options else "No aircraft has messages ahead to attack."
        )

    layout.register_painter(paint)
    paint("action")


def alert_feed(state: layout.ConsoleState, on_select) -> None:
    """Right-hand Live Alert Feed: risk-sorted rows, severity badges, filters.

    A row is built once, when its alert arrives, and then kept: the CSS
    ``order`` property ranks it, the filters hide it and it is deleted only
    when its alert is gone. Nothing tears the feed down while alerts stream
    in, so a click always reaches the handler of the row it landed on.
    """
    with ui.column().classes("w-full h-full no-wrap"):
        with ui.row().classes("items-center q-px-md q-pt-sm no-wrap w-full"):
            ui.label("LIVE ALERT FEED").classes("text-[10px] tracking-widest text-[#8b9bb4] font-bold")
            ui.space()
            count = ui.badge("0", color="red").props("dense")
        with ui.row().classes("q-px-md q-pb-xs gap-1 no-wrap"):
            for severity in layout.SEVERITIES:
                chip = ui.chip(severity.upper(), selectable=True, selected=True, color=layout.SEVERITY_COLOR[severity],
                               text_color="black").props("dense")
                chip.on_selection_change(lambda e, s=severity: _toggle(state, state.severity_filter, s, e.value))
        with ui.row().classes("q-px-md q-pb-sm gap-1 no-wrap"):
            for tag in ("real_recorded", "simulated_attack", "adversarial_perturbed"):
                chip = ui.chip(layout.PROVENANCE_LABEL[tag], selectable=True, selected=True,
                               color=layout.PROVENANCE_COLOR[tag], text_color="black").props("dense")
                chip.on_selection_change(lambda e, t=tag: _toggle(state, state.provenance_filter, t, e.value))
        ui.separator().classes("bg-[#22304d]")
        with ui.scroll_area().classes("w-full flex-1").style("min-height: 0; height: 100%"):
            holder = ui.column().classes("w-full gap-1 q-px-sm")
            empty = ui.label("No alerts yet — run a replay or inject an attack.").classes(
                "text-caption text-[#8b9bb4] q-pa-sm text-center")
    rows: dict[tuple, dict] = {}
    last = {"count": None, "empty": None}

    def paint(_: str) -> None:
        # rank, filter verdict and selection of every alert, in one pass over the risk-sorted list
        ranked = {
            _alert_key(alert): (rank, layout.severity_of(alert["risk_score"]) in state.severity_filter
                                and alert.get("data_source") in state.provenance_filter)
            for rank, alert in enumerate(state.alerts)
        }
        shown = sum(flag for _, flag in ranked.values())
        if last["count"] != shown:
            count.set_text(str(shown))
            last["count"] = shown
        if last["empty"] != (not shown):
            empty.set_visibility(not shown)
            last["empty"] = not shown
        for key in [key for key in rows if key not in ranked]:  # the list was reset or trimmed
            rows.pop(key)["row"].delete()
        for key, (rank, shown) in ranked.items():
            entry = rows.get(key)
            if entry is None:
                alert = state.alerts[rank]
                with holder:
                    row = _alert_row(state, alert, on_select)
                entry = rows[key] = {"row": row, "identity": alert["icao24"], "rank": None, "shown": None,
                                     "selected": alert["icao24"] == state.selected}  # the class was set on creation
            if entry["rank"] != rank:  # the CSS order property ranks the row; the element stays where it is
                entry["row"].style["order"] = str(rank)
                entry["rank"] = rank
            if entry["shown"] != shown:
                entry["row"].set_visibility(shown)
                entry["shown"] = shown
            selected = entry["identity"] == state.selected
            if entry["selected"] != selected:
                entry["row"].classes.append("sky-selected") if selected else entry["row"].classes.remove("sky-selected")
                entry["selected"] = selected

    layout.register_painter(paint)


def _alert_key(alert: dict) -> tuple:
    """What makes one alert: its session, its verdict time and its aircraft."""
    return (alert.get("session_id"), alert.get("timestamp"), alert.get("icao24"))


def _alert_row(state: layout.ConsoleState, alert: dict, on_select) -> ui.row:
    risk = float(alert["risk_score"])
    severity = layout.severity_of(risk)
    colour = layout.SEVERITY_COLOR[severity]
    identity = alert["icao24"]
    row = ui.row().classes("sky-alert-row w-full items-center q-px-sm q-py-xs gap-2 no-wrap")
    row.style["border-left-color"] = colour
    if identity == state.selected:
        row.classes.append("sky-selected")
    with row:
        ui.label(f"{risk:.0f}").classes("text-h6 sky-num font-bold").style(f"color:{colour}; min-width: 34px")
        with ui.column().classes("gap-0 flex-1"):
            ui.label(identity.upper()).classes("sky-mono text-caption font-bold")
            ui.label(_alert_subtitle(alert)).classes("text-[10px] text-[#8b9bb4]")
        ui.badge(severity.upper(), color=colour, text_color="black").props("dense")
        provenance = alert.get("data_source", "simulated_clean")
        ui.badge(layout.PROVENANCE_LABEL.get(provenance, provenance), color=layout.PROVENANCE_COLOR.get(provenance, "grey"),
                 text_color="black").props("dense outline")
    row.on("click", lambda _, identity=identity: on_select(identity))
    return row


def _alert_subtitle(alert: dict) -> str:
    attack = alert.get("attack_type") or ""
    stamp = str(alert.get("timestamp", ""))[11:19]
    return f"{attack.replace('_', ' ').upper() or 'ANOMALY'} · {stamp} UTC · conf {float(alert.get('confidence') or 0):.2f}"


def _toggle(state: layout.ConsoleState, collection: set, value: str, selected: bool) -> None:
    if selected:
        collection.add(value)
    else:
        collection.discard(value)
    state.alerts_revision += 1
    layout.repaint("action")


# ---------------------------------------------------------------------------
# View entry point
# ---------------------------------------------------------------------------


def build(state: layout.ConsoleState, api: layout.ApiClient, tabs):
    """Render the Live Airspace Monitor; returns its Start action for other views to reuse."""
    # The tab panel is a flex column, so percentage heights resolve to nothing
    # (the map ended up 0 px tall). The monitor takes a definite height instead,
    # matching the viewport minus the header, banner, tabs and panel padding.
    height = "calc(100vh - 192px)"
    with ui.row().classes("w-full no-wrap gap-0").style(f"height: {height}; min-height: 420px"):
        with ui.column().classes("flex-1 relative no-wrap").style("height: 100%; min-width: 0"):
            airspace = AirspaceMap(state, lambda identity: open_inspector(state, identity))
            airspace.tabs = tabs
            ui.context.client.sky_airspace = airspace
            start = replay_controls(state, api, airspace.clear)
            attack_injector(state, api)
        with ui.element("div").classes("sky-panel no-wrap flex column").style(
                "height: 100%; width: 360px; flex: none; border-left: 1px solid #22304d"):
            alert_feed(state, lambda identity: open_inspector(state, identity))
    layout.register_painter(airspace.paint)
    return start
