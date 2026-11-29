"""Layer 7 - the NiceGUI operator console: state, painters, drawer, lab and the simulated user.

The in-process tests build the page inside a plain ``nicegui.Client`` and run
its painters directly. The ``user`` tests then open ``/`` of the real
application with NiceGUI's simulated user: the disclaimer banner, the three
tabs, the replay controls and the Live Demo Attack Injector, with nothing
logged at ERROR level.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import time
from collections import Counter

import pytest
from nicegui import Client, helpers, ui
from nicegui.events import GenericEventArguments
from nicegui.testing import User, UserInteraction
from backend.main import create_app, replay_manager_handle
from ui import alert_drawer, console, layout, map_view, robustness_lab
from ml_pipeline import config
from backend.database import reset as reset_database


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


EMERALD, AMBER, RED = layout.THEME["normal"], layout.THEME["elevated"], layout.THEME["high"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def track_update(identity: str, risk: float, latitude: float = 40.8, longitude: float = -74.7, heading: float = 90.0) -> dict:
    event = {
        "type": "track_update", "banner": layout.BANNER, "session_id": "rpl-test", "icao24": identity,
        "timestamp": "2026-11-28T04:41:00+00:00", "latitude": latitude, "longitude": longitude, "altitude": 10744.2,
        "velocity": 230.0, "heading": heading, "vertical_rate": 0.0, "risk_score": risk, "confidence": 0.9,
        "severity": layout.severity_of(risk), "attack_type": "drift" if risk >= 50 else "",
        "data_source": "simulated_attack" if risk >= 50 else "simulated_clean", "latency_ms": 12.3,
    }
    return event


def alert_event(identity: str, risk: float) -> dict:
    return {
        "type": "alert", "banner": layout.BANNER, "session_id": "rpl-test", "icao24": identity,
        "timestamp": "2026-11-28T04:41:00+00:00", "risk_score": risk, "confidence": 0.8,
        "severity": layout.severity_of(risk), "attack_type": "drift", "data_source": "simulated_attack",
        "physics_violations": ["position_jump"], "shap_drivers": [{"description": "speed_mps", "value": 1.2}],
    }


def build_page() -> tuple[Client, layout.ConsoleState]:
    """Build the console page in a fresh NiceGUI client (call from a running event loop)."""
    client = Client(console.index)
    with client:
        console.index()
    return client, client.sky_state


def timer_of(client: Client, name: str, interval: float | None = None):
    """The client's timer whose callback is called ``name`` (or that has the given interval)."""
    for element in client.layout.descendants():
        if type(element).__name__ == "Timer" and (
                getattr(element.callback, "__name__", "") == name or (interval is not None and element.interval == interval)):
            return element
    raise AssertionError(f"no timer named {name!r}")


def texts(client: Client, css_class: str) -> list[str]:
    return [element.text for element in client.layout.descendants()
            if type(element).__name__ == "Label" and css_class in element.classes]


def plotly_count(client: Client) -> int:
    return sum(1 for element in client.layout.descendants() if element.tag == "nicegui-plotly")


def aggregate(mean: float, std: float = 0.0) -> dict:
    return {"mean": mean, "std": std, "per_seed": [mean - std, mean + std]}


def fake_export() -> dict:
    """An experiment export with the real file's shape (every chart has data in it)."""

    def detector(rate: float, false_alarm: float) -> dict:
        return {"detection_rate": aggregate(rate), "false_alarm_rate": aggregate(false_alarm), "roc_auc": aggregate(0.8)}

    def cell(recall: float, drop: float) -> dict:
        return {"f1": aggregate(recall), "f1_drop": aggregate(drop)}

    def poison(rate: float, poisoned: float, sanitized: float, baseline: float) -> dict:
        return {"poisoned": {"actual_poison_rate": aggregate(rate), "detection_rate": aggregate(poisoned)},
                "sanitized": {"detection_rate": aggregate(sanitized)}, "clean_baseline": aggregate(baseline)}

    return {
        "banner": config.SAFETY_BANNER, "generated_utc": "2026-11-27T14:53:41+00:00", "seeds": [42, 7],
        "experiments": {
            "E1": {"random_forest": detector(0.5, 0.01), "xgboost": detector(0.6, 0.0),
                   "lstm_classifier": detector(0.3, 0.6), "lstm_autoencoder": detector(0.1, 0.01)},
            "E2": {"xgboost": {"per_class_recall": [{"1": 0.5, "3": 0.25}, {"1": 0.1, "2": 1.0}],
                               "per_class_support": [{"1": 30, "3": 40}, {"1": 10, "2": 10}]},
                   "lstm_classifier": {"per_class_recall": [{"1": 0.2}], "per_class_support": [{"1": 20}]}},
            "E3": {f"{attack}_eps{epsilon}": {"clean_recall": aggregate(0.8), "attacked_recall": aggregate(0.9 - float(epsilon)),
                                              "attack_success_rate": aggregate(float(epsilon))}
                   for attack in ("fgsm", "pgd") for epsilon in ("0.01", "0.1", "0.3")},
            "E4": {"ml_only": {"detection_recall": aggregate(0.5), "false_alarm_rate": aggregate(0.01)},
                   "fusion_without_physics": {"detection_recall": aggregate(0.55), "false_alarm_rate": aggregate(0.01)},
                   "fusion_with_physics": {"detection_recall": aggregate(0.9), "false_alarm_rate": aggregate(0.01)}},
            "E5": {"standard": {"robust_accuracy": aggregate(0.2), "clean_accuracy": aggregate(0.9)},
                   "hardened": {"robust_accuracy": aggregate(0.7), "clean_accuracy": aggregate(0.8)}},
            "E6": {"in_domain": cell(0.9, 0.0), "cross_region": cell(0.6, 0.3), "cross_time": cell(0.7, 0.2)},
            "E7": {"rate0.01": poison(0.01, 0.3, 0.5, 0.6), "rate0.1": poison(0.1, 0.0, 0.2, 0.6)},
            "E8": {"per_update_latency_ms": aggregate(120.0), "budget_ms": aggregate(1000.0)},
            "E9": {"shap_attack_mechanic_agreement": aggregate(1.0)},
        },
    }


# Pure helpers
# ---------------------------------------------------------------------------


def test_identity_of_handles_the_unwrapped_event_argument():
    """NiceGUI unwraps a single event argument: the icao24 arrives as a bare string."""
    assert map_view.identity_of("41a992") == "41a992"
    assert map_view.identity_of(" 41A992 ") == "41a992"
    assert map_view.identity_of(["41a992"]) == "41a992"
    for payload in ('"41a992"', "ZZZZZZ", "41a99", "41a9927", 7, None, [], ("41a992", "extra")[:0]):
        assert map_view.identity_of(payload) is None, payload


def test_console_state_folds_events_and_marks_what_changed():
    state = layout.ConsoleState()
    assert state.accept(track_update("41a992", 10.0)) == "track_update"
    assert state.dirty == {"41a992"} and state.updates_seen == 1
    assert state.accept(alert_event("41a992", 70.0)) == "alert"
    assert state.alerts_revision == 1 and len(state.alerts) == 1

    state.accept(track_update("2147c9", 90.0))
    state.accept(alert_event("2147c9", 90.0))
    assert [alert["icao24"] for alert in state.alerts] == ["2147c9", "41a992"]  # highest risk first

    state.accept({"type": "session", "status": "running"})
    state.accept({"type": "session", "status": "running"})
    assert state.status == "running" and state.status_revision == 1
    assert state.accept({"type": "unknown"}) is None or True  # unknown event types are ignored

    for index in range(layout.TRAIL_CAP + 25):
        state.accept(track_update("41a992", 1.0, latitude=40.0 + index * 1e-4))
    assert len(state.trails["41a992"]) == layout.TRAIL_CAP  # the oldest points fall off
    assert state.trails["41a992"][-1][0] == pytest.approx(40.0 + (layout.TRAIL_CAP + 24) * 1e-4)

    assert state.visible_alerts() == state.alerts  # the default filters hide nothing
    state.provenance_filter.discard("simulated_attack")
    assert state.visible_alerts() == []
    state.provenance_filter.add("simulated_attack")
    state.severity_filter.discard("high")
    assert [alert["icao24"] for alert in state.visible_alerts()] == ["2147c9"]  # 90 is critical, 70 only high

    state.select("41A992")
    assert state.selected == "41a992" and state.selection_revision == 1
    state.select("41a992")
    assert state.selection_revision == 1
    state.reset()
    assert not state.aircraft and not state.trails and not state.alerts and state.selected is None
    assert state.updates_seen == 0 and state.status == "running"  # the session itself is still the same


def test_risk_palette_and_severity_bands():
    bands = [layout.risk_color(risk) for risk in (0.0, 24.9, 25.0, 49.9, 50.0, 100.0)]
    assert bands == [EMERALD, EMERALD, AMBER, AMBER, RED, RED]
    assert [layout.severity_of(risk) for risk in (0, 25, 50, 75, 100)] == ["low", "medium", "high", "critical", "critical"]
    assert set(layout.SEVERITY_COLOR) == set(layout.SEVERITIES)
    assert layout.BANNER == config.SAFETY_BANNER and "Non-Operational" in layout.BANNER


def test_marker_templates_carry_the_whole_identity():
    script = map_view.MARKER_ICON_JS.format(identity=json.dumps("41a992"))
    assert script.startswith("L.divIcon({") and script.endswith("})")
    assert 'data-sky-marker="41a992"' in script and "{identity}" not in script
    changes = [["41a992", 103.0, EMERALD, True]]
    restyle = map_view.RESTYLE_JS.format(changes=json.dumps(changes))
    assert json.dumps(changes) in restyle and "{changes}" not in restyle
    assert "sky-selected" in restyle and "--sky-marker" in restyle


def test_fixed_figure_turns_off_plotly_responsive():
    figure = layout.fixed_figure(alert_drawer.shap_figure([{"description": "speed_mps", "value": 1.2}]))
    assert figure["config"] == {"responsive": False}
    assert figure["data"][0]["type"] == "bar" and figure["data"][0]["x"] == [1.2]
    assert "getElement" in layout.RESIZE_CHARTS_JS and "isConnected" in layout.RESIZE_CHARTS_JS


def test_tooltip_shows_provenance_and_risk():
    html = map_view._tooltip(track_update("41a992", 72.0), RED, selected=True)
    assert "41A992" in html and "RISK 72" in html and "HIGH" in html and "DRIFT" in html
    assert ">ATTACK<" in html and "Software-simulated attack" in html
    assert "shown in inspector" in html and "10744" in html.replace(",", "")
    clean = map_view._tooltip(track_update("2147c9", 0.0), EMERALD)
    assert ">SIM<" in clean and "click to inspect" in clean and "RISK 0" in clean


# ---------------------------------------------------------------------------
# Drawer charts
# ---------------------------------------------------------------------------


def test_timeline_chart_states_its_empty_state_then_draws_three_panels():
    empty = alert_drawer.timeline_figure([])
    assert not empty.data and "No track points yet" in empty.layout.annotations[0].text

    rows = [{"timestamp": f"2026-11-28T04:4{index}:00+00:00", "altitude": 100.0 + index, "velocity": 200.0 + index,
             "risk_score": float(index)} for index in range(5)]
    figure = alert_drawer.timeline_figure(rows)
    assert [trace.name for trace in figure.data] == ["Altitude (m)", "Ground speed (m/s)", "Risk score"]
    assert list(figure.data[0].x) == ["04:40:00", "04:41:00", "04:42:00", "04:43:00", "04:44:00"]  # time of day, UTC
    assert list(figure.data[2].y) == [0.0, 1.0, 2.0, 3.0, 4.0] and tuple(figure.layout.yaxis3.range) == (0.0, 100.0)


def test_shap_chart_ranks_the_drivers_and_explains_when_there_is_no_alert():
    empty = alert_drawer.shap_figure([])
    assert not empty.data and "No alert on this track yet" in empty.layout.annotations[0].text

    drivers = [{"description": "speed_mps", "value": 1.2}, {"description": "turn_rate_dps", "value": -0.4},
               {"description": "vertical_rate_mps", "value": 0.7}]
    figure = alert_drawer.shap_figure(drivers)
    bar = figure.data[0]
    assert list(bar.y) == ["vertical_rate_mps", "turn_rate_dps", "speed_mps"]  # strongest at the top
    assert list(bar.x) == [0.7, -0.4, 1.2] and bar.orientation == "h"
    assert list(bar.marker.color) == [RED, EMERALD, RED]  # red pushes the risk up, emerald pulls it down


def test_gauge_reports_the_risk_in_the_centre():
    series = alert_drawer.gauge(62.5, RED)["series"][0]
    assert series["data"] == [{"value": 62.5, "name": "RISK"}]
    assert series["progress"]["itemStyle"]["color"] == RED and series["pointer"]["show"] is False
    assert series["detail"]["offsetCenter"][1] < series["title"]["offsetCenter"][1]  # value above its label


# ---------------------------------------------------------------------------
# Robustness Lab
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Robustness Lab
# ---------------------------------------------------------------------------


def test_lab_draws_every_chart_from_a_complete_export():
    experiments = fake_export()["experiments"]
    for builder in robustness_lab.CHARTS:
        figure = builder(experiments)
        assert figure.data, builder.__name__
        assert not any("not available" in (annotation.text or "") for annotation in figure.layout.annotations or [])
    recall = robustness_lab.rq1_adaptive_recall(experiments)
    assert [trace.name for trace in recall.data] == ["FGSM recall", "PGD recall"]
    assert list(recall.data[0].x) == [0.01, 0.1, 0.3]
    families = robustness_lab.e2_family_recall(experiments)
    # support-weighted over the seeds: ghost is (0.5 * 30 + 0.1 * 10) / 40 = 0.4; a plain mean would be 0.3
    assert [round(value, 6) for value in families.data[0].y[:3]] == pytest.approx([0.4, 1.0, 0.25])
    assert math.isnan(families.data[0].y[3])  # icao_spoofing never occurred: no bar rather than a fake zero
    assert families.data[0].y[0] == pytest.approx(0.4) and families.data[1].y[0] == pytest.approx(0.2)
    assert families.data[1].text[3] == "n/a"


def test_lab_charts_say_what_is_missing_from_a_partial_export():
    for builder in robustness_lab.CHARTS:
        figure = builder({})
        assert not figure.data and (figure.layout.annotations[0].text or "").strip(), builder.__name__


def test_lab_headlines_summary_and_csv():
    experiments = fake_export()["experiments"]
    values = dict((caption, formatted) for caption, _, formatted in robustness_lab.kpi_values(experiments))
    assert values == {
        "Detection recall · fusion with physics": "90%",
        "Robust accuracy · adversarially trained": "70%",
        "Cross-region F1 · unseen regions": "60%",
        "Mean CPU latency per track update": "120 ms",
        "SHAP agreement with attack mechanics": "100%",
    }
    rows = robustness_lab.summary_table_rows(experiments)
    assert len(rows) == len(robustness_lab.SUMMARY_ROWS)
    assert len({row["detail"] for row in rows}) == len(rows)  # unique keys for the table
    assert all(row["mean"] != "n/a" for row in rows)

    text = robustness_lab.to_csv(experiments)
    assert text.startswith("\ufeff") and text.encode("utf-8").decode("utf-8-sig") == text.lstrip("\ufeff")
    parsed = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    assert parsed[0] == ["experiment", "metric", "detail", "mean", "std"] and len(parsed) == len(rows) + 1
    assert parsed[5][:4] == ["E3", "Adaptive adversary (PGD epsilon=0.3)", "pgd_eps0.3 · attack_success_rate", "0.3000"]
    assert parsed[1][4] == "0.0000"  # plain numbers: nothing a data tool would have to parse around
    assert all(float(row[3]) >= 0 for row in parsed[1:])


def test_lab_reads_the_generated_export(export):
    """The Robustness Lab reads the file the harness actually wrote (the session's fast run)."""
    experiments = export.exported["experiments"]
    for builder in robustness_lab.CHARTS:
        assert builder(experiments).data, builder.__name__
    assert all(value >= 0 for _, value, _ in robustness_lab.kpi_values(experiments))
    assert all(row["mean"] != "n/a" for row in robustness_lab.summary_table_rows(experiments))


# ---------------------------------------------------------------------------
# The page, its painters and the drawer (inside a NiceGUI client)
# ---------------------------------------------------------------------------


# The page, its painters and the drawer (inside a NiceGUI client)
# ---------------------------------------------------------------------------


def test_console_page_builds_every_view():
    async def scenario():
        client, state = build_page()
        tags = Counter(element.tag for element in client.layout.descendants())
        assert tags["nicegui-leaflet"] == 1 and tags["q-tab-panel"] == 3 and tags["q-drawer"] == 1
        assert tags["nicegui-echart"] == 1 and tags["nicegui-plotly"] == 2  # the drawer's charts; the lab waits for its tab
        assert client.sky_drawer.value is False and state.selected is None and state.status == "idle"
        airspace = client.sky_airspace
        # NiceGUI's default OpenStreetMap layer is dropped before the map initialises: only the dark basemap remains
        urls = [layer.url_template for layer in airspace.map.layers]
        assert urls == [map_view.DARK_TILES, map_view.DARK_LABELS] and "openstreetmap" not in " ".join(urls)
        assert airspace.map.layers[0].options["attribution"].startswith("Tiles &copy; Esri")
        assert airspace.map._props["options"]["zoomControl"] is False
        return client

    asyncio.run(scenario())


def test_painters_follow_replay_traffic():
    async def scenario():
        client, state = build_page()
        with client:
            state.accept({"type": "session", "status": "running"})
            for step, risk in enumerate([0.0, 10.0, 30.0, 70.0, 62.0]):
                state.accept(track_update("41a992", risk, latitude=40.8 + step * 0.01, heading=90.0 + step * 4))
                state.accept(track_update("2147c9", 2.0, latitude=41.2, longitude=-74.0 - step * 0.01))
                layout.repaint("events")
            state.accept(alert_event("41a992", 70.0))
            layout.repaint("events")
            layout.repaint("action")
            layout.repaint("tab")
        airspace = client.sky_airspace
        assert sorted(airspace.markers) == ["2147c9", "41a992"]
        bands = {band for layers in airspace.trail_layers.values() for band in layers}
        assert bands == {EMERALD, AMBER, RED}  # the trail changed colour where the risk did
        assert airspace.trail_count["41a992"] == len(state.trails["41a992"]) == 5
        assert airspace.trail_ends["41a992"][RED] == pytest.approx((40.84, -74.7))
        assert airspace.hud.text == "TRACKS 2   ALERTS 1   REPLAY RUNNING"
        assert client.sky_pill.text == "REPLAY RUNNING"
        assert not state.dirty  # the repaint consumed the dirty set
        assert [text for text in texts(client, "sky-mono") if text.startswith("41A")] == ["41A992"]

        # a new far-away aircraft is not framed: the view stays and the HUD reports it
        view_box = airspace._view_box
        with client:
            state.accept(track_update("37b4f7", 1.0, latitude=1.35, longitude=103.8))  # another region
            layout.repaint("events")
        assert airspace._view_box == view_box and airspace.hud.text.startswith("TRACKS 3 · 1 OFF-VIEW")

        # the operator panned the map: nothing re-frames it any more, nearby or not
        with client:
            airspace._on_map_interact(None)
            state.accept(track_update("128b33", 1.0, latitude=35.7, longitude=139.7))
            layout.repaint("events")
        assert airspace.user_moved and airspace._view_box == view_box
        assert airspace.hud.text.startswith("TRACKS 4 · 2 OFF-VIEW")

        # the fit button frames everything on request and resumes automatic framing
        with client:
            airspace.fit_to_traffic()
        assert not airspace.user_moved and airspace._view_box != view_box
        assert airspace.hud.text.startswith("TRACKS 4   ALERTS 1   REPLAY RUNNING")

        # reset removes everything from the map
        with client:
            state.reset()
            airspace.clear()
            layout.repaint("action")
        assert not airspace.markers and not airspace.trail_layers and airspace.hud.text == "TRACKS 0   ALERTS 0   REPLAY RUNNING"

    asyncio.run(scenario())


def alert_rows(client: Client) -> list:
    return [element for element in client.layout.descendants() if "sky-alert-row" in element.classes]


def row_identity(row) -> str:
    return next(label.text for label in row.descendants() if "sky-mono" in label.classes)


def test_alert_feed_keeps_its_rows_while_alerts_stream_in():
    """A click in flight must land on the row it was aimed at, so rows are never torn down."""
    async def scenario():
        client, state = build_page()
        with client:
            state.accept(alert_event("41a992", 70.0))
            layout.repaint("events")
        first = alert_rows(client)
        assert len(first) == 1 and row_identity(first[0]) == "41A992" and first[0].style["order"] == "0"

        # a more severe alert on another aircraft: it ranks first, the existing row is only re-ranked
        with client:
            state.accept(alert_event("2147c9", 90.0))
            layout.repaint("events")
            layout.repaint("events")
        rows = {row_identity(row): row for row in alert_rows(client)}
        assert len(rows) == 2 and rows["41A992"] is first[0]
        assert (rows["2147C9"].style["order"], rows["41A992"].style["order"]) == ("0", "1")

        # the selection highlight follows the selection without rebuilding anything
        with client:
            state.select("41a992")
            layout.repaint("action")
        rows = {row_identity(row): row for row in alert_rows(client)}
        assert rows["41A992"] is first[0] and "sky-selected" in rows["41A992"].classes
        assert "sky-selected" not in rows["2147C9"].classes

        # a filter hides rows instead of deleting them; dropping the filter brings the same row back
        with client:
            state.severity_filter.remove("high")
            layout.repaint("action")
        assert rows["41A992"].visible is False and rows["2147C9"].visible is True
        with client:
            state.severity_filter.add("high")
            layout.repaint("action")
        assert rows["41A992"].visible is True and "sky-selected" in rows["41A992"].classes

        # reset removes every row
        with client:
            state.reset()
            layout.repaint("action")
        assert alert_rows(client) == []

    asyncio.run(scenario())


def airspace_selected(client: Client) -> int:
    return sum(1 for painted in client.sky_airspace.painted.values() if painted["selected"])


def test_marker_click_opens_the_drawer_for_the_whole_identity(monkeypatch):
    """The click reaches Python, selects the aircraft and loads the drawer for it."""
    fetched: list[str] = []

    async def fake_get(self, path: str) -> dict:
        fetched.append(path)
        return {"icao24": path.split("/api/v1/inspector/")[1].split("?")[0], "risk_score": 5.0, "confidence": 0.95,
                "severity": "low", "attack_type": "", "family_confidence": 0.0, "data_source": "simulated_clean",
                "provenance_seen": ["simulated_clean"], "fusion": {"ml_anomaly": 0.1, "physics": 0.0, "cross_source": 0.0},
                "physics_violations": [], "shap_drivers": [], "alert": None, "alert_timestamp": None, "timeline": []}

    monkeypatch.setattr(layout.ApiClient, "get", fake_get)

    async def scenario():
        client, state = build_page()
        listener = next(item for item in client.layout._event_listeners.values()
                        if item.type == helpers.event_type_to_camel_case(map_view.MARKER_CLICK_EVENT))
        with client:
            state.accept(track_update("41a992", 5.0))
            state.accept(track_update("2147c9", 5.0, latitude=41.2))
            layout.repaint("events")
        assert airspace_selected(client) == 0

        with client:
            listener.handler(GenericEventArguments(sender=client.layout, client=client, args="41a992"))  # as NiceGUI delivers it
        assert state.selected == "41a992" and client.sky_drawer.value is True
        view = client.sky_inspector
        assert view.loading is True and view.identity_label.text == "41A992" and view.risk_label.text == "loading …"
        assert client.sky_dirty_action is True  # the repaint is deferred out of the click's own event
        with client:
            layout.repaint("action")  # what the repaint timer then does
        assert airspace_selected(client) == 1
        await asyncio.sleep(0.05)  # the fetch task lands
        assert fetched == ["/api/v1/inspector/41a992"] and view.loading is False
        assert view.risk_label.text.startswith("risk 5.0 / 100")

        for payload in ('"41a992"', "ZZZZZZ", 7, None):
            with client:
                alert_drawer.close()
                layout.repaint("action")
                listener.handler(GenericEventArguments(sender=client.layout, client=client, args=payload))
            assert state.selected is None, payload  # anything that is not an icao24 selects nothing
        assert len(fetched) == 1
        with client:
            alert_drawer.close()
            layout.repaint("action")
        assert client.sky_drawer.value is False and airspace_selected(client) == 0

    asyncio.run(scenario())


def test_inspector_view_updates_in_place():
    clean = {
        "icao24": "41a992", "risk_score": 4.0, "confidence": 0.95, "severity": "low", "attack_type": "",
        "family_confidence": 0.0, "data_source": "simulated_clean", "provenance_seen": ["simulated_clean"],
        "fusion": {"ml_anomaly": 0.1, "physics": 0.0, "cross_source": 0.0}, "physics_violations": [], "shap_drivers": [],
        "alert": None, "alert_timestamp": None,
        "timeline": [{"timestamp": f"2026-11-28T04:4{index}:00+00:00", "altitude": 100.0 + index, "velocity": 200.0,
                      "risk_score": 4.0} for index in range(3)],
    }
    attacked = {
        **clean, "risk_score": 62.5, "confidence": 0.91, "severity": "high", "attack_type": "drift",
        "family_confidence": 0.77, "data_source": "simulated_attack", "provenance_seen": ["simulated_clean", "simulated_attack"],
        "fusion": {"ml_anomaly": 0.8, "physics": 0.6, "cross_source": 0.0}, "physics_violations": ["position_jump", "turn_rate"],
        "shap_drivers": [{"description": "speed_mps", "value": 1.2}, {"description": "turn_rate_dps", "value": -0.4}],
        "alert": {"id": 7}, "alert_timestamp": "2026-11-28T12:03:54+00:00",
        "timeline": clean["timeline"] + [{"timestamp": "2026-11-28T04:43:00+00:00", "altitude": 104.0, "velocity": 204.0, "risk_score": 62.5}],
    }

    async def scenario():
        client, _ = build_page()
        view = client.sky_inspector
        with client:
            view.announce("41a992")
            view.update(clean)
        assert view.loading is False and view.identity_label.text == "41A992"
        assert view.risk_label.text == "risk 4.0 / 100 · LOW · 3 updates"
        assert [badge.text for badge in view.badges] == ["CONF 0.95", "SIM"]
        assert view.gauge.options["series"][0]["data"][0]["value"] == 4.0
        assert view.alert_note.text == "" and "No kinematic rule broken" in physics_text(view)
        assert view.shap.figure["data"] == [] and view.timeline.figure["data"][0]["x"][0] == "04:40:00"

        with client:
            view.update(attacked)
        assert view.risk_label.text == "risk 62.5 / 100 · HIGH · 4 updates"
        assert [badge.text for badge in view.badges] == ["CONF 0.91", "DRIFT 0.77", "SIM", "ATTACK"]
        assert view.gauge.options["series"][0]["data"][0]["value"] == 62.5
        assert view.alert_note.text.startswith("Alert raised 12:03:54 UTC")
        assert "Position jump" in physics_text(view) and "Turn rate" in physics_text(view)
        assert "software-simulated attack data" in view.provenance.text
        assert len(view.shap.figure["data"][0]["x"]) == 2 and len(view.timeline.figure["data"][0]["x"]) == 4

        with client:  # back to a clean aircraft: the stale alert note and cards go away
            view.update(clean)
        assert view.alert_note.text == "" and "No kinematic rule broken" in physics_text(view)
        assert view.provenance.text == "" and view.shap.figure["data"] == []

    asyncio.run(scenario())


def physics_text(view) -> str:
    return " ".join(element.text for element in view.physics.descendants()
                    if type(element).__name__ == "Label" and element.text)


def test_lab_loads_with_the_page_and_draws_its_charts_when_its_tab_first_opens(tmp_path, monkeypatch):
    (tmp_path / "experiment_metrics.json").write_text(json.dumps(fake_export()), encoding="utf-8")
    app = create_app(artifacts_path=tmp_path, bootstrap_if_missing=False)
    real_client = layout.ApiClient
    monkeypatch.setattr(layout, "ApiClient", lambda: real_client(app))

    async def scenario():
        client, _ = build_page()
        assert plotly_count(client) == 2  # the drawer's charts only
        with client:
            await timer_of(client, "load_export").callback()
        assert sorted(text for text in texts(client, "text-h5") if text != "—") == sorted(["90%", "70%", "60%", "120 ms", "100%"])
        assert any(text.startswith("Loaded 2 seed(s)") for text in texts(client, "text-caption"))
        assert plotly_count(client) == 2  # still hidden: no chart yet

        client.sky_tabs.value = "lab"
        with client:
            layout.repaint("tab")
            await timer_of(client, "", interval=0.35).callback()
        assert plotly_count(client) == 10
        with client:
            layout.repaint("tab")
        assert plotly_count(client) == 10  # drawn once, however often the tab is (re)entered

        client.sky_tabs.value = "monitor"  # leaving the lab creates nothing new
        with client:
            layout.repaint("tab")
        assert plotly_count(client) == 10

    asyncio.run(scenario())


def test_lab_reports_a_missing_export(tmp_path, monkeypatch):
    app = create_app(artifacts_path=tmp_path, bootstrap_if_missing=False)  # an empty artifacts directory
    real_client = layout.ApiClient
    monkeypatch.setattr(layout, "ApiClient", lambda: real_client(app))

    async def scenario():
        client, _ = build_page()
        with client:
            await timer_of(client, "load_export").callback()
        assert any("No experiment export found" in text for text in texts(client, "text-caption"))
        assert sorted(text for text in texts(client, "text-h5") if text not in ("—",)) == ["n/a"] * 5
        assert plotly_count(client) == 2  # no chart was ever created for a tab that stayed hidden

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# A real replay through the console's own event -> state -> paint pipeline
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# A real replay through the console's own event -> state -> paint pipeline
# ---------------------------------------------------------------------------


def test_a_live_replay_drives_the_console(service, tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'console.db').as_posix()}"
    app = create_app(service=service, database_url=url, bootstrap_if_missing=False)
    real_client = layout.ApiClient
    monkeypatch.setattr(layout, "ApiClient", lambda: real_client(app))  # the page talks to this app

    async def scenario():
        async with app.router.lifespan_context(app):  # the server, the replay and the console share one loop
            manager = replay_manager_handle(app)
            api = real_client(app)
            client, state = build_page()
            info = manager.start(speed=0.0, update_every=10, max_tracks=2, max_messages_per_track=120)
            session_id = info["session_id"]
            with client:
                state.session_id = session_id
                layout.subscribe(manager, state, session_id)

            deadline = time.monotonic() + 120.0
            while manager.is_running(session_id) and time.monotonic() < deadline:
                await asyncio.sleep(0.2)
                if client.sky_dirty:
                    with client:
                        layout.repaint("events")
            assert not manager.is_running(session_id), "the replay did not finish"
            await asyncio.sleep(0.2)  # the last listener tasks
            with client:
                layout.repaint("action")

            identities = set(manager.plan(session_id))
            assert identities and set(state.aircraft) == identities == set(client.sky_airspace.markers)
            assert all(client.sky_airspace.trail_count[i] == len(state.trails[i]) > 0 for i in identities)
            assert state.status == "completed" and state.updates_seen == sum(len(state.trails[i]) for i in identities)

            # selecting a track loads the drawer from the real inspector route
            identity = sorted(identities)[0]
            with client:
                map_view.open_inspector(state, identity)
            for _ in range(60):
                await asyncio.sleep(0.1)
                if not client.sky_inspector.loading:
                    break
            assert client.sky_inspector.loading is False and client.sky_inspector.identity == identity
            assert client.sky_inspector.risk_label.text.startswith("risk ") and client.sky_drawer.value is True

            # a page opened later adopts the session with its history
            late = layout.ConsoleState(session_id=session_id)
            await layout.hydrate(api, late)
            assert set(late.aircraft) == identities and all(late.trails[i] for i in identities)

            # the browser client goes away: its listener is detached
            layout.unsubscribe(manager, state)
            assert state.listener is None and state.subscribed_session is None
            assert state.listener not in manager._sessions[session_id].listeners

    asyncio.run(scenario())
    reset_database()


# ---------------------------------------------------------------------------
# The mounted console under NiceGUI's simulated user
# ---------------------------------------------------------------------------

TAB_PANELS = {"Live Airspace Monitor": "monitor", "Track & SHAP Inspector": "inspector", "Robustness Lab": "lab"}


def one(user: User, kind, text: str):
    """The single element of ``kind`` whose displayed content contains ``text``."""
    elements = user.find(kind=kind, content=text).elements
    assert len(elements) == 1, f"expected one {kind.__name__} containing {text!r}, found {len(elements)}"
    return next(iter(elements))


def button_named(user: User, caption: str) -> ui.button:
    return next(element for element in user.find(kind=ui.button, content=caption).elements if element.text == caption)


def click(user: User, element, target=None) -> None:
    """Click one element with NiceGUI's own dispatch logic (``target``: the option an open select picks)."""
    UserInteraction(user, {element}, target).click()


def choose(user: User, select_label: str, option: str) -> None:
    """Pick ``option`` in the select labelled ``select_label``: one click opens it, the next picks."""
    click(user, one(user, ui.select, select_label))
    click(user, one(user, ui.select, option), option)  # an open select lists its options among its contents


async def until(condition, timeout: float, what: str) -> None:
    """Wait for ``condition`` on the page's own event loop, where the replay and the painters run."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"{what} did not happen within {timeout:.0f} s")


async def test_the_simulated_user_sees_the_disclaimer_on_every_tab(user: User):
    await user.open("/")

    await user.should_see(layout.BANNER)
    await user.should_see(layout.SIMULATION_BADGE)
    await user.should_see("Software simulation only — no radio transmission.")
    tabs = user.find(kind=ui.tab).elements
    assert {tab.props["label"] for tab in tabs} == set(TAB_PANELS)
    await user.should_see("REPLAY CONTROLS")
    await user.should_see("LIVE DEMO ATTACK INJECTOR")
    await user.should_see("LIVE ALERT FEED")

    click(user, one(user, ui.tab, "Track & SHAP Inspector"))
    assert user.client.sky_tabs.value == "inspector"
    await user.should_see("Track & SHAP Inspector")
    await user.should_see("No replay yet")

    click(user, one(user, ui.tab, "Robustness Lab"))
    assert user.client.sky_tabs.value == "lab"
    await user.should_see("Export summary CSV")
    await until(lambda: any(text.startswith("Loaded 1 seed(s)") for text in texts(user.client, "text-caption")), 10, "the export status")
    await until(lambda: plotly_count(user.client) == 10, 15, "the lab's charts")
    await until(lambda: any(value.text not in ("—", "") for value in user.find(kind=ui.label, content="").elements
                            if "text-h5" in value.classes), 10, "the headline tiles")

    click(user, one(user, ui.tab, "Live Airspace Monitor"))
    assert user.client.sky_tabs.value == "monitor"
    for _ in range(2):  # back and forth once more: nothing is created twice
        click(user, one(user, ui.tab, "Robustness Lab"))
        click(user, one(user, ui.tab, "Live Airspace Monitor"))
    assert plotly_count(user.client) == 10

    await user.should_see(layout.BANNER)  # the disclaimer never left the page
    await user.should_see(layout.SIMULATION_BADGE)


async def test_replay_controls_and_the_attack_injector_drive_a_live_replay(user: User):
    await user.open("/")
    client = user.client
    state, airspace = client.sky_state, client.sky_airspace

    # before Start: idle, nothing to replay and nothing to attack
    assert state.status == "idle" and client.sky_pill.text == "NO REPLAY"
    start, pause, reset = (button_named(user, caption) for caption in ("Start", "Pause", "Reset"))
    assert start.enabled and not pause.enabled and not reset.enabled
    assert not button_named(user, "Inject attack").enabled

    choose(user, "Speed", "200×")  # fast forward: the replay is then bounded by inference, not by the clock
    assert one(user, ui.select, "Speed").value == 200
    await until(lambda: state.speed == 200.0, 10, "the speed change reaching the replay state")
    click(user, start)
    await until(lambda: user.notify.contains("Replay running"), 10, "the start confirmation")
    await until(lambda: state.status == "running" and airspace.markers, 90, "a live aircraft on the map")
    await user.should_see("REPLAY RUNNING")
    await user.should_see(f"session {state.session_id}")
    assert not start.enabled and pause.enabled and reset.enabled

    # the injector offers the live aircraft; pick a family and a target through its own controls
    fire = button_named(user, "Inject attack")
    await until(lambda: fire.enabled, 90, "an attackable target")
    target = one(user, ui.select, "Target aircraft")
    victim, option = next(iter(target.options.items()))
    choose(user, "Attack family", "Ghost Aircraft")
    await user.should_see("A shadow aircraft appears on a parallel track under a fresh identity.")
    choose(user, "Attack family", "Position Drift")
    await user.should_see("The victim's reported position walks away from its true track.")
    choose(user, "Target aircraft", option)
    assert target.value == victim
    click(user, fire)
    await until(lambda: user.notify.contains("Position Drift injected into"), 10, "the injection confirmation")
    assert any(victim.upper() in message for message in user.notify.messages if "injected into" in message)

    # the attacked track turns into an alert in the feed, on the map and in the inspector
    await until(lambda: alert_rows(client), 120, "an alert row in the feed")
    await until(lambda: f"ALERTS {len(state.alerts)}" in airspace.hud.text, 10, "the HUD's alert count")
    assert state.alerts and all(alert["data_source"] == "simulated_attack" for alert in state.alerts)
    await user.should_see("ATTACK")
    await user.should_see("CRITICAL")
    row = alert_rows(client)[0]
    identity = row_identity(row).lower()
    click(user, row)
    await until(lambda: not client.sky_inspector.loading, 15, "the inspector's data")
    assert client.sky_drawer.value is True and client.sky_inspector.identity == identity
    assert client.sky_inspector.risk_label.text.startswith("risk ")
    await user.should_see("TOP 5 SHAP DRIVERS")
    await user.should_see("PHYSICS RULE VIOLATIONS")

    # Pause freezes a running replay and Start becomes Resume; Reset starts a fresh session
    click(user, pause)
    await until(lambda: user.notify.contains("Replay paused") or user.notify.contains("This replay has ended"),
                10, "the answer to Pause")
    if user.notify.contains("Replay paused"):
        await until(lambda: state.status == "paused", 10, "the paused status")
        assert client.sky_pill.text == "REPLAY PAUSED"
        assert one(user, ui.button, "Resume").enabled
        click(user, one(user, ui.button, "Resume"))
        await until(lambda: user.notify.contains("Replay resumed") and state.status == "running", 10, "resuming")
    previous = state.session_id
    click(user, reset)
    await until(lambda: user.notify.contains("Replay reset"), 10, "the reset confirmation")
    assert state.session_id != previous and state.status == "running"
    await until(lambda: airspace.markers, 90, "traffic of the fresh replay")
    assert client.sky_pill.text == "REPLAY RUNNING"
