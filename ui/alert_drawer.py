"""Track & SHAP Inspector: a slide-over right drawer for one aircraft.

Opens when a map marker or an alert row is clicked. It shows, top to bottom:

- a risk gauge (``ui.echart``) with the confidence badge and identity;
- the fusion breakdown: ML vs physics vs cross-source evidence bars;
- the triggered physics rules as red warning cards;
- an interactive ``ui.plotly`` time series of altitude, ground speed and risk;
- the top-5 SHAP attributions as a horizontal ``ui.plotly`` bar chart.

The drawer's elements are built once per client and updated in place (gauge
options, bar widths, chart figures), so a refresh never flickers. While the
drawer is open it follows the replay: it reloads its aircraft at most every
:data:`REFRESH_SECONDS`.

The Inspector tab lists every aircraft of the session with its verdict and
the session's alerts; either opens the drawer.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from nicegui import ui

from ml_pipeline import config
from . import layout

DRAWER_WIDTH = 560
#: Shortest pause between two reloads of an open drawer that follows the replay (seconds).
REFRESH_SECONDS = 2.0
#: After this long without data, an open drawer fetches again (seconds).
LOAD_TIMEOUT = 4.0

MUTED = layout.THEME["muted"]
BORDER = layout.THEME["border"]
CAPTION = "text-[10px] tracking-widest text-[#8b9bb4] font-bold"
CELL = "text-caption q-px-xs items-center"

#: The three evidence streams, in display order.
FUSION_STREAMS = (("ml_anomaly", "ML anomaly", layout.THEME["accent"]),
                  ("physics", "Physics", layout.THEME["high"]),
                  ("cross_source", "Cross-source", layout.THEME["perturbed"]))
CROSS_SOURCE_NOTE = ("Needs a paired GNSS reference stream, which a replay does not carry: "
                     "it is shown as an unfused stream and stays at 0.00.")
RULE_TEXT = {
    "position_jump": "Position jump — consecutive messages further apart than reachable",
    "horizontal_acceleration": "Horizontal acceleration beyond the class limit",
    "climb_rate": "Climb rate beyond the class limit",
    "descent_rate": "Descent rate beyond the class limit",
    "turn_rate": "Turn rate beyond the class limit",
}

_DRAWER_ATTR = "sky_drawer"
_INSPECTOR_ATTR = "sky_inspector"
_LAST_FETCH_ATTR = "sky_inspector_fetch"
#: Name of the global event raised by the Escape key while the drawer is open.
CLOSE_EVENT = "sky-inspector-close"


# ---------------------------------------------------------------------------
# Drawer lifecycle
# ---------------------------------------------------------------------------


def install(state: layout.ConsoleState) -> None:
    """Create the drawer shell once during page construction.

    NiceGUI elements belong to the page's element tree, so the drawer is
    created up front (hidden) rather than on first click; opening it later
    only updates the elements that already exist inside it.

    The drawer is non-modal: it slides over the map but keeps the map, the
    injector and the feed usable (the operator's theme neutralises Quasar's
    backdrop), and Escape or the close button dismiss it.
    """
    client = ui.context.client
    if hasattr(client, _DRAWER_ATTR):
        return
    with ui.right_drawer(value=False, fixed=True, bordered=True, elevated=True).props(
            f"width={DRAWER_WIDTH} behavior='mobile'").style("background: #111a2e; color: #e6edf7") as drawer:
        setattr(client, _DRAWER_ATTR, drawer)
        with ui.column().classes("w-full gap-2 no-wrap overflow-hidden").style("height: 100%"):
            with ui.row().classes("items-center no-wrap w-full"):
                ui.label("TRACK & SHAP INSPECTOR").classes(CAPTION)
                ui.space()
                ui.button(icon="close", on_click=close).props("flat dense round color=grey-5").tooltip("Close")
            with ui.scroll_area().classes("w-full flex-1").style("min-height: 0"):
                with ui.column().classes("w-full gap-2 q-pr-sm") as body:
                    setattr(client, _INSPECTOR_ATTR, _InspectorView())

    def on_toggle(event) -> None:
        """Closing the drawer (Escape or the button) also clears the selection."""
        if not event.value:
            state.select(None)
            layout.repaint("action")

    drawer.on_value_change(on_toggle)
    ui.on(CLOSE_EVENT, lambda _: close())

    async def install_escape() -> None:
        """Escape closes the open drawer (unless a menu is open, which takes the key)."""
        ui.run_javascript(f"""
            if (!window.skyInspectorEsc) {{
              window.skyInspectorEsc = true;
              document.addEventListener('keydown', (e) => {{
                if (e.key === 'Escape' && !document.querySelector('.q-menu')) emitEvent("{CLOSE_EVENT}");
              }});
            }}
        """)

    ui.timer(0.1, install_escape, once=True)

    def paint(reason: str) -> None:
        """Follow the replay: reload the open drawer when its aircraft received data."""
        if not drawer.value or not state.selected:
            return
        changed = reason != "events" or state.selected in state.dirty
        if changed and time.monotonic() - getattr(client, _LAST_FETCH_ATTR, 0.0) >= REFRESH_SECONDS:
            _fetch(client, state, state.selected)

    layout.register_painter(paint)


def open(state: layout.ConsoleState, alert_id: int | None = None) -> None:
    """Show the drawer for ``state.selected`` and load it.

    Synchronous on purpose: it runs inside a NiceGUI event context, which an
    asyncio task would outlive. It captures the client and state now, then
    schedules the asynchronous fetch against them.
    """
    client = ui.context.client
    identity = state.selected
    drawer = getattr(client, _DRAWER_ATTR, None)
    if drawer is None or not identity:
        return
    drawer.value = True
    view = getattr(client, _INSPECTOR_ATTR, None)
    if view is not None:
        view.announce(identity)
    _fetch(client, state, identity, alert_id)
    # self-healing: if the load has not landed shortly, fetch again rather than
    # leave the operator on "loading …"
    ui.timer(LOAD_TIMEOUT, lambda: _refetch_if_loading(client, state, identity), once=True)


def _refetch_if_loading(client, state: layout.ConsoleState, identity: str) -> None:
    view = getattr(client, _INSPECTOR_ATTR, None)
    if client.is_deleted or view is None or not view.loading or state.selected != identity:
        return
    layout.log.warning("inspector load for %s did not land within %.0f s; fetching again", identity, LOAD_TIMEOUT)
    _fetch(client, state, identity)


def close() -> None:
    """Close the drawer and drop the selection."""
    client = ui.context.client
    state = layout.get_state()
    drawer = getattr(client, _DRAWER_ATTR, None)
    if drawer is not None:
        drawer.value = False
    state.select(None)
    layout.repaint("action")


def _fetch(client, state: layout.ConsoleState, identity: str, alert_id: int | None = None) -> None:
    """Load ``identity`` into the drawer as a background task (the click handler stays snappy)."""
    setattr(client, _LAST_FETCH_ATTR, time.monotonic())
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # no event loop: nothing can be fetched (unit tests call _load directly)
        return
    loop.create_task(_load(client, state, identity, alert_id)).add_done_callback(_report_task_error)


def _report_task_error(task: asyncio.Task) -> None:
    """A failure inside the load task must reach the log at once, not when it is garbage-collected."""
    if not task.cancelled() and task.exception() is not None:
        layout.log.error("loading the inspector failed", exc_info=task.exception())


async def _load(client, state: layout.ConsoleState, identity: str, alert_id: int | None = None) -> None:
    """Fetch the inspector payload and paint it.

    Runs as a detached task, so every NiceGUI call is made inside ``client``'s
    element context. A response for an aircraft that is no longer selected —
    the operator clicked another one meanwhile — is dropped.
    """
    query = f"?session_id={state.session_id}" if state.session_id else ""
    if alert_id is not None:
        query += f"&alert_id={alert_id}"
    try:
        data = await layout.ApiClient().get(f"/api/v1/inspector/{identity}{query}")
    except layout.ApiError as error:
        if client.is_deleted or state.selected != identity:
            return
        with client:
            if error.status == 404:
                ui.notify(f"No track data for {identity.upper()} yet", type="warning", position="bottom-right")
            else:
                layout.report("Inspector", error)
        return
    except Exception as error:
        if client.is_deleted or state.selected != identity:
            return
        with client:
            layout.report("Inspector", error)
        return
    if client.is_deleted or state.selected != identity:
        return
    try:
        with client:
            view = getattr(client, _INSPECTOR_ATTR, None)
            if view is not None:
                view.update(data)
    except Exception as error:  # never leave the drawer on "loading …" without a word
        with client:
            layout.report("Inspector", error)


# ---------------------------------------------------------------------------
# The drawer's elements
# ---------------------------------------------------------------------------


@contextmanager
def _card(title: str, icon: str | None = None):
    with ui.card().classes("sky-panel-alt w-full q-pa-sm").props("flat dense"):
        with ui.row().classes("items-center no-wrap gap-1"):
            if icon:
                ui.icon(icon).classes("text-red-400 text-sm")
            ui.label(title).classes(CAPTION)
        yield


class _InspectorView:
    """The drawer's elements, built once per client and updated in place."""

    def __init__(self) -> None:
        self.identity: str | None = None
        self.loading = False
        self._badges: tuple = ()
        self._rules: tuple | None = None  # None until the first paint, so an empty list is drawn too
        with ui.row().classes("items-center no-wrap gap-3 w-full"):
            with ui.element("div").style("position: relative; width: 96px; height: 96px; flex: none"):
                self.gauge = ui.echart(gauge(0.0, layout.THEME["normal"]), renderer="svg").classes("w-24 h-24")
            with ui.column().classes("gap-0"):
                self.identity_label = ui.label("—").classes("sky-mono text-h5 font-bold")
                self.risk_label = ui.label("").classes("text-caption")
                self.badges = ui.row().classes("gap-1 no-wrap q-mt-xs")
        with _card("FUSION BREAKDOWN"):
            self.fusion_rows = [(stream, *_bar(name, colour)) for stream, name, colour in FUSION_STREAMS]
            ui.label(CROSS_SOURCE_NOTE).classes("text-[10px] text-[#8b9bb4] q-mt-xs")
        with _card("PHYSICS RULE VIOLATIONS", icon="warning"):
            self.alert_note = ui.label("").classes("text-[10px] text-[#8b9bb4]")
            self.physics = ui.column().classes("w-full gap-1")
        with _card("TRACK TIMELINE — ALTITUDE, GROUND SPEED, RISK"):
            self.timeline = ui.plotly(layout.fixed_figure(timeline_figure([]))).classes("w-full")
        with _card("TOP 5 SHAP DRIVERS — WHY THIS ALERT"):
            self.shap = ui.plotly(layout.fixed_figure(shap_figure([]))).classes("w-full")
        self.provenance = ui.label("").classes("text-[10px] text-amber-300 q-px-xs")
        ui.label(config.SAFETY_BANNER).classes("text-[10px] text-[#8b9bb4] q-px-xs")

    def announce(self, identity: str) -> None:
        """Another aircraft was selected: say so while its data loads."""
        self.identity, self.loading = identity, True
        self.identity_label.set_text(identity.upper())
        self.risk_label.set_text("loading …")

    def update(self, data: dict) -> None:
        self.loading = False
        risk = float(data["risk_score"])
        colour = layout.risk_color(risk)
        points = data.get("timeline", [])
        self.identity = data["icao24"]
        self.identity_label.set_text(self.identity.upper())
        self.risk_label.set_text(f"risk {risk:.1f} / 100 · {str(data['severity']).upper()} · {len(points)} updates")
        self.risk_label.style(f"color:{colour}")
        options = self.gauge.options  # the chart re-renders from this dict on update()
        options.clear()
        options.update(gauge(risk, colour))
        self.gauge.update()

        # violations and SHAP drivers describe the alert, which may predate the latest point
        stamp = str(data.get("alert_timestamp") or "")
        self.alert_note.set_text(
            f"Alert raised {stamp[11:19]} UTC — the violations and SHAP drivers below explain that alert."
            if stamp else ""
        )
        confidence = float(data["confidence"])
        badges = ((f"CONF {confidence:.2f}", _confidence_color(confidence)),) + tuple(self._data_badges(data))
        if badges != self._badges:
            self._badges = badges
            self.badges.clear()
            with self.badges:
                for text, colour_of in badges:
                    ui.badge(text, color=colour_of, text_color="black").props("dense outline")
        fusion = data.get("fusion", {})
        for stream, fill, value in self.fusion_rows:
            amount = float(fusion.get(stream) or 0.0)
            fill.style(f"width:{max(2, min(100, amount * 100)):.0f}%")
            value.set_text(f"{amount:.2f}")
        rules = tuple(data.get("physics_violations", []))
        if rules != self._rules:
            self._rules = rules
            self.physics.clear()
            with self.physics:
                if not rules:
                    with ui.row().classes("items-center no-wrap gap-1 q-px-xs"):
                        ui.icon("check_circle").classes("text-emerald-400 text-sm")
                        ui.label("No kinematic rule broken in this window.").classes("text-caption text-[#8b9bb4]")
                for rule in rules:
                    with ui.row().classes("items-center no-wrap gap-2 w-full q-px-sm q-py-xs rounded").style(
                            "background: rgba(248,113,113,.12); border: 1px solid rgba(248,113,113,.45)"):
                        ui.icon("error").classes("text-red-400")
                        ui.label(RULE_TEXT.get(rule, rule.replace("_", " ").capitalize())).classes("text-caption text-red-200")
        self.timeline.update_figure(layout.fixed_figure(timeline_figure(points)))
        self.shap.update_figure(layout.fixed_figure(shap_figure(data.get("shap_drivers", [])[:5])))
        seen = data.get("provenance_seen", [])
        attacked = {config.DataSource.SIMULATED_ATTACK.value, config.DataSource.ADVERSARIAL_PERTURBED.value} & set(seen)
        self.provenance.set_text(
            "This track contains software-simulated attack data. It is not a real airspace event." if attacked else ""
        )

    @staticmethod
    def _data_badges(data: dict) -> list[tuple[str, str]]:
        """(text, colour) of the attack-family and provenance badges."""
        badges = []
        if data.get("attack_type"):
            family = data["attack_type"].replace("_", " ").upper()
            if data.get("family_confidence"):
                family += f" {float(data['family_confidence']):.2f}"
            badges.append((family, "red"))
        for tag in data.get("provenance_seen", []):
            badges.append((layout.PROVENANCE_LABEL.get(tag, tag), layout.PROVENANCE_COLOR.get(tag, "grey")))
        return badges


def _bar(name: str, colour: str):
    """One labelled evidence bar; returns its fill and value elements."""
    with ui.row().classes("items-center no-wrap gap-2 w-full q-mt-xs"):
        ui.label(name).classes("text-caption w-24").style(f"color:{MUTED}")
        with ui.element("div").classes("flex-1 h-2 rounded overflow-hidden").style(f"background:{BORDER}"):
            fill = ui.element("div").classes("h-2").style(f"width:2%; background:{colour}; transition: width .3s")
        value = ui.label("0.00").classes("text-caption sky-num w-10 text-right").style(f"color:{colour}")
    return fill, value


def _confidence_color(confidence: float) -> str:
    return layout.THEME["normal"] if confidence >= 0.8 else layout.THEME["elevated"] if confidence >= 0.5 else MUTED


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def gauge(risk: float, colour: str) -> dict:
    """ECharts options for the 0-100 risk gauge (an open arc with the value in its centre)."""
    return {
        "series": [{
            "type": "gauge", "startAngle": 220, "endAngle": -40, "min": 0, "max": 100,
            "radius": "94%", "center": ["50%", "58%"],
            "progress": {"show": True, "width": 10, "roundCap": True, "itemStyle": {"color": colour}},
            "axisLine": {"roundCap": True, "lineStyle": {"width": 10, "color": [[1, BORDER]]}},
            "axisTick": {"show": False}, "splitLine": {"show": False}, "axisLabel": {"show": False},
            "pointer": {"show": False}, "anchor": {"show": False},
            "title": {"show": True, "offsetCenter": [0, "38%"], "color": MUTED, "fontSize": 9},
            "detail": {"valueAnimation": True, "offsetCenter": [0, "-4%"], "fontSize": 22, "color": colour,
                       "formatter": "{value}", "fontWeight": "bold"},
            "data": [{"value": round(risk, 1), "name": "RISK"}],
        }],
        "tooltip": {"show": False},
    }


def _dark(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=layout.THEME["text"], size=11),
    )
    figure.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(size=9))
    figure.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(size=9))
    return figure


def _annotated(figure: go.Figure, message: str, height: int) -> go.Figure:
    """An empty chart that says what is missing instead of showing blank axes."""
    _dark(figure)
    figure.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    figure.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                          font=dict(color=MUTED, size=11), align="center")
    return figure


def timeline_figure(rows: list[dict]) -> go.Figure:
    """Altitude, ground speed and risk over the track, as three stacked panels sharing the time axis."""
    if not rows:
        return _annotated(go.Figure(), "No track points yet.", 300)
    stamps = [str(row["timestamp"])[11:19] for row in rows]
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07)
    figure.add_trace(go.Scatter(x=stamps, y=[row.get("altitude") for row in rows], name="Altitude (m)",
                                line=dict(color=layout.THEME["accent"], width=1.5),
                                hovertemplate="alt %{y:,.0f} m<extra></extra>"), row=1, col=1)
    figure.add_trace(go.Scatter(x=stamps, y=[row.get("velocity") for row in rows], name="Ground speed (m/s)",
                                line=dict(color=layout.THEME["normal"], width=1.5),
                                hovertemplate="gs %{y:,.1f} m/s<extra></extra>"), row=2, col=1)
    risks = [float(row.get("risk_score") or 0.0) for row in rows]
    figure.add_trace(go.Scatter(x=stamps, y=risks, name="Risk score", line=dict(color=layout.THEME["high"], width=2),
                                fill="tozeroy", fillcolor="rgba(248,113,113,.18)",
                                hovertemplate="risk %{y:.1f}<extra></extra>"), row=3, col=1)
    _dark(figure)
    figure.update_layout(
        height=300, margin=dict(l=52, r=16, t=20, b=32), hovermode="x unified", showlegend=False,
    )
    figure.update_yaxes(title_text="Alt m", row=1, col=1)
    figure.update_yaxes(title_text="GS m/s", row=2, col=1)
    figure.update_yaxes(title_text="Risk", range=[0, 100], row=3, col=1)
    for panel in (1, 2, 3):  # at most eight time labels, however long the track
        figure.update_xaxes(type="category", showgrid=False, nticks=8, row=panel, col=1)
    figure.update_xaxes(title_text="time (UTC)", row=3, col=1)
    return figure


def shap_figure(drivers: list[dict]) -> go.Figure:
    """The top SHAP attributions as horizontal bars (red pushes the risk up, emerald pulls it down)."""
    if not drivers:
        return _annotated(
            go.Figure(),
            "No alert on this track yet.<br>SHAP attributions appear when the fusion engine flags it.",
            190,
        )
    labels = [driver["description"] for driver in drivers][::-1]
    values = [float(driver["value"]) for driver in drivers][::-1]
    colours = [layout.THEME["high"] if value > 0 else layout.THEME["normal"] for value in values]
    figure = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colours,
        text=[f"{value:+.2f}" for value in values], textposition="outside",
        hovertemplate="%{y}<br>SHAP %{x:+.3f}<extra></extra>",
    ))
    _dark(figure)
    figure.update_layout(
        height=190, margin=dict(l=8, r=52, t=8, b=8), showlegend=False,
        yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=10)),
        xaxis=dict(title=dict(text="SHAP value (impact on risk)", font=dict(size=9)), zerolinecolor=MUTED),
    )
    return figure


# ---------------------------------------------------------------------------
# The Inspector tab
# ---------------------------------------------------------------------------

#: Column captions of the track table; the widths are shared by its rows.
COLUMNS = (("AIRCRAFT", "w-24"), ("RISK", "w-16"), ("SEVERITY", "w-24"), ("PROVENANCE", "w-28"), ("ATTACK", "flex-1"),
           ("ALT m", "w-24"), ("GS m/s", "w-24"), ("", "w-24"))


def register_tab(state: layout.ConsoleState, on_select, on_start=None) -> None:
    """The Inspector tab: every aircraft of the session with its verdict; a click opens the drawer."""
    with ui.column().classes("w-full q-pa-lg gap-3"):
        with ui.row().classes("items-center no-wrap w-full"):
            with ui.column().classes("gap-0"):
                ui.label("Track & SHAP Inspector").classes("text-h6 font-bold")
                ui.label("Click an aircraft or an alert: the inspector opens as a slide-over drawer with the risk gauge, "
                         "fusion breakdown, physics violations, the track timeline and the top-5 SHAP drivers.").classes(
                    "text-caption text-[#8b9bb4]")
            ui.space()
            summary = ui.badge("0 AIRCRAFT", color="sky").props("outline dense")
        holder = ui.column().classes("w-full gap-2")
    drawn = {"signature": None}

    def paint(_: str) -> None:
        rows = sorted(state.aircraft.items(), key=lambda item: (-float(item[1]["risk_score"]), item[0]))
        signature = (
            state.session_id, state.selection_revision, len(state.alerts),
            tuple((identity, round(float(event["risk_score"]), 1), event.get("data_source"), event.get("attack_type"))
                  for identity, event in rows),
        )
        if signature == drawn["signature"]:
            return
        drawn["signature"] = signature
        summary.set_text(f"{len(rows)} AIRCRAFT · {len(state.alerts)} ALERTS")
        holder.clear()
        with holder:
            if not state.session_id:
                with ui.card().classes("sky-panel w-full q-pa-lg"):
                    ui.label("No replay yet").classes("text-subtitle1 font-bold")
                    ui.label("Start a replay to populate the monitor and this list.").classes("text-caption text-[#8b9bb4] q-mb-sm")
                    if on_start is not None:
                        ui.button("Start a replay", icon="play_arrow").props("unelevated color=emerald").on("click", on_start)
                return
            if not rows:
                ui.label("The replay is running; no aircraft has reported yet.").classes("text-caption text-[#8b9bb4]")
            else:
                _table(rows, state, on_select)
            _alerts(state, on_select)

    layout.register_painter(paint)


def _table(rows, state: layout.ConsoleState, on_select) -> None:
    """One row per aircraft: identity, risk, severity, provenance, attack family and kinematics."""
    with ui.card().classes("sky-panel w-full q-pa-sm").props("flat dense"):
        with ui.row().classes("w-full items-center no-wrap gap-2 q-px-sm q-py-xs"):
            for caption, width in COLUMNS:
                ui.label(caption).classes(f"{CELL} {width} font-bold").style("color: #8b9bb4; font-size: 10px")
        ui.separator().classes("bg-[#22304d]")
        for identity, event in rows:
            risk = float(event["risk_score"])
            severity = layout.severity_of(risk)
            provenance = event.get("data_source", "simulated_clean")
            with ui.row().classes("sky-clickable w-full items-center no-wrap gap-2 q-px-sm q-py-xs rounded").style(
                    "background: var(--sky-alt)" if identity == state.selected else "") as row:
                ui.label(identity.upper()).classes(f"{CELL} w-24 sky-mono font-bold")
                ui.label(f"{risk:.0f}").classes(f"{CELL} w-16 sky-num font-bold").style(f"color:{layout.SEVERITY_COLOR[severity]}")
                with ui.element("div").classes(f"{CELL} w-24"):
                    ui.badge(severity.upper(), color=layout.SEVERITY_COLOR[severity], text_color="black").props("dense")
                with ui.element("div").classes(f"{CELL} w-28"):
                    ui.badge(layout.PROVENANCE_LABEL.get(provenance, provenance),
                             color=layout.PROVENANCE_COLOR.get(provenance, "grey"), text_color="black").props("dense outline")
                ui.label(str(event.get("attack_type") or "").replace("_", " ").upper() or "—").classes(f"{CELL} flex-1")
                ui.label(f"{event.get('altitude') or 0:,.0f}").classes(f"{CELL} w-24 sky-num text-right")
                ui.label(f"{event.get('velocity') or 0:,.1f}").classes(f"{CELL} w-24 sky-num text-right")
                ui.button("Inspect", icon="manage_search").props("dense flat color=sky").classes(f"{CELL} w-24")
            row.on("click", lambda _, identity=identity: on_select(identity))


def _alerts(state: layout.ConsoleState, on_select) -> None:
    with ui.card().classes("sky-panel w-full q-pa-sm").props("flat dense"):
        ui.label(f"ALERTS · {len(state.alerts)}").classes(CAPTION)
        if not state.alerts:
            ui.label("No alert in this session so far.").classes("text-caption text-[#8b9bb4] q-mt-xs")
        for alert in sorted(state.alerts, key=lambda item: -float(item["risk_score"]))[:50]:
            identity = alert["icao24"]
            risk = float(alert["risk_score"])
            severity = layout.severity_of(risk)
            with ui.row().classes("sky-clickable w-full items-center no-wrap gap-2 q-px-sm q-py-xs rounded").style(
                    f"border-left: 3px solid {layout.SEVERITY_COLOR[severity]}") as row:
                ui.label(f"{risk:.0f}").classes("text-subtitle1 sky-num font-bold").style(
                    f"color:{layout.SEVERITY_COLOR[severity]}; min-width: 34px")
                with ui.column().classes("gap-0 flex-1"):
                    ui.label(f"{identity.upper()} · {(alert.get('attack_type') or 'ANOMALY').replace('_', ' ').upper()}").classes(
                        "sky-mono text-caption font-bold")
                    ui.label(f"{str(alert.get('timestamp', ''))[11:19]} UTC · conf {float(alert.get('confidence') or 0):.2f} · "
                             f"{len(alert.get('physics_violations') or [])} physics rules").classes("text-[10px] text-[#8b9bb4]")
                ui.badge(severity.upper(), color=layout.SEVERITY_COLOR[severity], text_color="black").props("dense")
            row.on("click", lambda _, identity=identity: on_select(identity))
