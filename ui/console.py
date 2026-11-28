"""Console assembly: one page, three tabs, mounted onto the FastAPI app.

``mount`` is called from ``backend.main`` *after* every REST and WebSocket
route is registered, because a mount at ``/`` claims any path no earlier
route owns (see ``backend/__init``).

The page is built once per browser client. Everything that changes afterwards
is painted by the views' painters, which :mod:`ui.layout` runs on the client's
repaint timer; see there for the event -> state -> repaint pipeline.
"""

from __future__ import annotations

from nicegui import ui

from . import alert_drawer, layout, map_view, robustness_lab


@ui.page("/", title=layout.TITLE)
def index() -> None:
    """The operator console page."""
    layout.add_theme()
    state = layout.get_state()
    api = layout.ApiClient()
    client = ui.context.client

    layout.header(state)
    # the non-operational disclaimer sits directly under the header on every tab
    layout.banner()
    tabs = client.sky_tabs = layout.tabs()

    def on_tab_change(_) -> None:
        # Inactive panels are detached from the DOM: painters re-apply what only
        # works on attached elements (marker styles, map size) and the lab draws
        # its charts the first time its panel is on screen.
        layout.repaint("tab")

    with ui.tab_panels(tabs, value="monitor", on_change=on_tab_change).classes("w-full bg-[#0b1220]"):
        with ui.tab_panel("monitor"):
            start = map_view.build(state, api, tabs)
        with ui.tab_panel("inspector"):
            alert_drawer.register_tab(state, lambda identity: map_view.open_inspector(state, identity), start)
        with ui.tab_panel("lab"):
            robustness_lab.register_tab(api, tabs)

    # the slide-over inspector lives in the page tree, hidden until a track is selected
    alert_drawer.install(state)
    layout.start_paint_loop()
    ui.timer(0.1, layout.install_chart_resize, once=True)


def mount(app) -> None:
    """Mount the console onto the FastAPI application."""
    ui.run_with(
        app,
        title=layout.TITLE,
        dark=True,
        favicon="🛡️",
        mount_path="/",
        show_welcome_message=False,
    )
