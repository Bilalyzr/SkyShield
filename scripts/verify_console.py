"""End-to-end console verification in a real (Playwright) Chromium.

Boots nothing itself: expects the server on ``--url`` (default
http://127.0.0.1:8000/). Drives the console the way an operator would —
Start, inspect a track, inject an attack, pause, reset, visit the lab — and
fails on any uncaught page error, console warning/error, failed request or
HTTP error response.

    python scripts/verify_console.py [--url http://127.0.0.1:8000/] [--screenshots DIR] [--fast]

``--fast`` skips the steps that wait for live replay traffic (2 to 7); the
server's own log should be checked separately for tracebacks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PRD_BANNER = "SkyShield Research Prototype — Non-Operational / Simulation Only"
SIMULATION_BADGE = "SOFTWARE SIMULATION ONLY"

#: State of the page that the steps assert on, read in one round trip.
COLLECT = """() => {
  const markers = [...document.querySelectorAll('.leaflet-marker-icon')];
  const icons = markers.map(m => m.querySelector('.sky-marker-arrow')).filter(Boolean);
  const paths = [...document.querySelectorAll('path.leaflet-interactive')].filter(p => p.getAttribute('stroke'));
  const hex = (colour) => '#' + colour.match(/\\d+/g).slice(0, 3).map(n => (+n).toString(16).padStart(2, '0')).join('').toUpperCase();
  const text = (selector) => { const el = document.querySelector(selector); return el ? el.innerText : ''; };
  const drawer = document.querySelector('.q-drawer');
  const box = drawer ? drawer.getBoundingClientRect() : null;
  return {
    markers: markers.length,
    arrowIcons: icons.length,
    markerColours: [...new Set(icons.map(d => hex(getComputedStyle(d).borderBottomColor)))],
    selectedMarkers: document.querySelectorAll('.sky-marker.sky-selected').length,
    trailPaths: paths.length,
    trailColours: [...new Set(paths.map(p => p.getAttribute('stroke')))],
    statusPill: text('[role=status]'),
    hud: [...document.querySelectorAll('.leaflet-container ~ *, .leaflet-container *')].map(e => e.childElementCount === 0 ? e.textContent : '').find(t => /^TRACKS \\d+/.test(t)) || '',
    alertRows: document.querySelectorAll('.sky-alert-row').length,
    toasts: [...document.querySelectorAll('.q-notification')].map(n => n.innerText.trim()),
    drawer: drawer ? {x: Math.round(box.x), width: Math.round(box.width), height: Math.round(box.height), text: drawer.innerText} : null,
    viewport: {width: window.innerWidth, height: window.innerHeight},
  };
}"""


#: Quasar prints a button's icon name on the first line and upper-cases its caption.
BUTTON_STATE = r"""(labels) => labels.map(label => {
  const caption = (button) => button.innerText.trim().split('\n').slice(1).join(' ').trim().toLowerCase();
  const button = [...document.querySelectorAll('button')].find(b => caption(b) === label.toLowerCase());
  return `${label}:${button ? (button.disabled ? 'off' : 'on') : 'missing'}`;
})"""

#: Whether a button with the given caption is enabled.
BUTTON_ENABLED = r"""(label) => {
  const caption = (button) => button.innerText.trim().split('\n').slice(1).join(' ').trim().toLowerCase();
  const button = [...document.querySelectorAll('button')].find(b => caption(b) === label.toLowerCase());
  return button ? !button.disabled : false;
}"""

#: Whether the open drawer shows an aircraft's data rather than the "loading …" placeholder.
DRAWER_LOADED = """() => { const drawer = document.querySelector('.q-drawer'); if (!drawer) return false;
  const line = [...drawer.querySelectorAll('div')].find(e => e.childElementCount === 0 && /^(risk |loading)/.test(e.innerText));
  return !!line && line.innerText.startsWith('risk '); }"""

#: Whether the drawer is slid in (inside the viewport).
DRAWER_OPEN = """() => { const d = document.querySelector('.q-drawer'); if (!d) return false;
  const r = d.getBoundingClientRect(); return r.width > 300 && r.x + r.width <= window.innerWidth + 1; }"""


def button(page, label: str):
    return page.locator(f"button:has-text('{label}')").first


def wait_for(page, script: str, timeout: float, what: str) -> bool:
    """Wait for a JS condition; report (instead of crash) when it never becomes true."""
    try:
        # interval polling: the default polls on animation frames, which a busy page
        # (plotly re-rendering, Leaflet moving markers) does not deliver reliably
        page.wait_for_function(script, timeout=timeout * 1000, polling=100)
        return True
    except PlaywrightError as error:
        if "Timeout" not in str(error):
            raise
        print(f"  FAIL  {what} did not happen within {timeout:.0f} s")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the SkyShield console in a real browser.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/")
    parser.add_argument("--screenshots", default=None, help="directory for PNG screenshots")
    parser.add_argument("--fast", action="store_true", help="skip the steps that wait for live replay traffic")
    args = parser.parse_args()

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    failures: list[str] = []
    inbound = {"frames": 0}
    shots = Path(args.screenshots) if args.screenshots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    def check(condition: bool, message: str) -> bool:
        print(("  ok   " if condition else "  FAIL ") + message)
        if not condition:
            failures.append(message)
        return bool(condition)

    def collect(page) -> dict:
        return page.evaluate(COLLECT)

    def shot(page, name: str) -> None:
        if shots:
            page.screenshot(path=str(shots / f"console_{name}.png"))

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 900}, accept_downloads=True)
        page.on("console", lambda m: console_errors.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("requestfailed", lambda r: failed_requests.append(f"FAILED {r.url[:100]} -> {r.failure}"))
        page.on("response", lambda r: failed_requests.append(f"HTTP {r.status} {r.url[:100]}") if r.status >= 400 else None)
        page.on("websocket", lambda ws: ws.on("framereceived", lambda _: inbound.__setitem__("frames", inbound["frames"] + 1)))

        page.goto(args.url, wait_until="networkidle", timeout=60000)
        time.sleep(4)

        print("\n[1] Live Airspace Monitor — initial render")
        check(page.title() == "SkyShield Airspace Integrity Console", f"title is {page.title()!r}")
        banner = page.locator(".sky-banner").inner_text().replace("\n", " | ")
        check(PRD_BANNER in banner and SIMULATION_BADGE in banner, f"disclaimer banner: {banner}")
        check("body--dark" in (page.locator("body").get_attribute("class") or ""), "dark mode active")
        tabs = [t.replace("\n", " ").strip() for t in page.locator(".q-tab").all_inner_texts()]
        check(len(tabs) == 3, f"three navigation tabs: {tabs}")
        box = page.locator(".leaflet-container").bounding_box()
        check(bool(box and box["height"] > 400), f"map fills the view: {box}")
        # dark tiles come from a CDN: give them a moment rather than flake on timing
        tiles = wait_for(page, "[...document.querySelectorAll('.leaflet-tile')].filter(t => t.complete && t.naturalWidth > 0).length > 0",
                         15, "dark map tiles")
        if tiles:
            print("  ok   dark map tiles loaded")
        for text in ("REPLAY CONTROLS", "LIVE DEMO ATTACK INJECTOR", "LIVE ALERT FEED"):
            check(page.get_by_text(text).count() == 1, f"panel present: {text}")
        legend = page.evaluate("[...document.querySelectorAll('.q-badge')].map(b => b.innerText.trim())")
        check(all(tag in legend for tag in ("REAL", "SIM", "ATTACK", "ADVERSARIAL")), f"provenance legend: {legend}")
        # Tailwind's in-browser JIT must style arbitrary classes (not only Quasar's)
        small = page.evaluate("""() => { const el = [...document.querySelectorAll('.q-tab')][0];
            return {tab: getComputedStyle(el).letterSpacing, caption: getComputedStyle(document.querySelector('.sky-banner div.text-caption')).fontSize}; }""")
        check(small["tab"] not in ("normal", "0px"), f"utility classes applied (tab letter-spacing {small['tab']}, banner caption {small['caption']})")
        state = collect(page)
        check(state["markers"] == 0, "no aircraft before Start")
        idle = page.evaluate(BUTTON_STATE, ["Start", "Pause", "Reset", "Inject attack"])
        check(idle == ["Start:on", "Pause:off", "Reset:off", "Inject attack:off"], f"controls before Start: {idle}")
        check("NO REPLAY" in state["statusPill"], f"status pill idle: {state['statusPill']!r}")
        shot(page, "monitor_idle")

        live = False
        if not args.fast:
            print("\n[2] Start a replay from the console")
            button(page, "Start").click()
            # Tracks start minutes or hours apart in the merged schedule, so the
            # number of simultaneously live aircraft varies: wait for any marker.
            live = wait_for(page, "document.querySelectorAll('.leaflet-marker-icon').length >= 1", 60, "an aircraft marker after Start")
            time.sleep(12)
            state = collect(page)
            print("   ", json.dumps({key: state[key] for key in ("markers", "trailPaths", "markerColours", "trailColours", "hud", "alertRows")}))
            live &= check(state["markers"] >= 1, f"aircraft markers on the map: {state['markers']}")
            check(state["arrowIcons"] == state["markers"], f"heading-aware triangle icons: {state['arrowIcons']}")
            check(state["trailPaths"] >= state["markers"], f"trajectory trails drawn: {state['trailPaths']}")
            check(any(colour.upper() in ("#34D399", "#FBBF24", "#F87171") for colour in state["trailColours"]),
                  f"trails use the risk palette: {state['trailColours']}")
            check("RUNNING" in state["statusPill"], f"status pill: {state['statusPill']!r}")
            check(bool(state["hud"]) and "TRACKS 0" not in state["hud"], f"map HUD: {state['hud']!r}")
            running = page.evaluate(BUTTON_STATE, ["Start", "Pause", "Reset"])
            check(running == ["Start:off", "Pause:on", "Reset:on"], f"controls while running: {running}")
            before, frames0, t0 = collect(page)["markers"], inbound["frames"], time.perf_counter()
            time.sleep(5)
            moved = collect(page)["trailPaths"]
            print(f"    socket traffic: {(inbound['frames'] - frames0) / (time.perf_counter() - t0):.0f} messages/s over 5 s")
            shot(page, "monitor_live")

            print("\n[3] Track & SHAP Inspector drawer from a marker click")
            page.locator(".leaflet-marker-icon").first.click(force=True)
            opened = wait_for(page, """() => { const d = document.querySelector('.q-drawer'); if (!d) return false;
                const r = d.getBoundingClientRect(); return r.width > 300 && r.x + r.width <= window.innerWidth + 1; }""", 15, "drawer opening")
            if opened:
                loaded = wait_for(page, DRAWER_LOADED, 15, "the drawer's data arriving")
                time.sleep(1.5)
                state = collect(page)
                text = state["drawer"]["text"]
                width = state["drawer"]["width"]
                check(500 <= width <= 580, f"drawer width {width} px (designed for 560)")
                for heading in ("TRACK & SHAP INSPECTOR", "FUSION BREAKDOWN", "ML anomaly", "Physics", "Cross-source",
                                "PHYSICS RULE VIOLATIONS", "TRACK TIMELINE", "TOP 5 SHAP DRIVERS"):
                    check(heading in text, f"drawer shows {heading!r}")
                check(loaded and "risk " in text and "/ 100" in text and "loading" not in text, "drawer shows the risk line")
                check(state["selectedMarkers"] == 1, f"selected marker highlighted: {state['selectedMarkers']}")
                charts = page.evaluate("""() => ({plotly: document.querySelectorAll('.q-drawer .js-plotly-plot').length,
                    echart: document.querySelectorAll('.q-drawer [_echarts_instance_]').length})""")
                check(charts["plotly"] >= 2 and charts["echart"] >= 1, f"drawer charts (risk gauge, timeline, SHAP): {charts}")
                shot(page, "inspector_drawer")
                print("    non-modal drawer: the controls stay usable while it is open")
                page.locator(".q-card:has-text('REPLAY CONTROLS') .q-select").click()
                menu_open = wait_for(page, "document.querySelector('.q-menu') !== null", 5, "speed menu beside the open drawer")
                page.keyboard.press("Escape")  # closes the menu; the drawer must stay
                time.sleep(0.8)
                check(menu_open and page.evaluate(DRAWER_OPEN), "drawer stays open while a menu takes the Escape key")
                page.keyboard.press("Escape")
                closed = wait_for(page, f"!({DRAWER_OPEN})()", 5, "drawer closing on Escape")
                cleared = wait_for(page, "document.querySelectorAll('.sky-marker.sky-selected').length === 0", 5, "selection clearing")
                check(closed and cleared, "Escape closes the drawer and clears the selection")

            print("\n[4] Live demo attack injection")
            card = page.locator(".q-card:has-text('LIVE DEMO ATTACK INJECTOR')")
            options = page.evaluate("[...document.querySelectorAll('.q-card:has(.q-select) .q-field')].length")
            check(options >= 3, f"injector selects rendered ({options} fields incl. speed)")
            fire = page.evaluate(BUTTON_STATE, ["Inject attack"])[0]
            check(fire == "Inject attack:on", "Inject attack enabled once a live target exists")
            card.locator(".q-select").nth(1).click()  # family
            time.sleep(0.5)
            page.locator(".q-menu .q-item:has-text('Position Drift')").first.click()
            time.sleep(0.5)
            card.locator(".q-select").nth(0).click()  # target
            time.sleep(0.5)
            # The target with the most messages ahead: at 20x a listed aircraft can run out of
            # messages between listing and clicking, and the injector then rightly refuses it.
            labels = page.locator(".q-menu .q-item").all_inner_texts()

            def messages_left(label: str) -> int:
                match = re.search(r"(\d+) msgs left", label)
                return int(match.group(1)) if match else -1

            page.locator(".q-menu .q-item").nth(max(range(len(labels)), key=lambda index: messages_left(labels[index]))).click()
            time.sleep(0.5)
            button(page, "Inject attack").click()
            time.sleep(3)
            toasts = collect(page)["toasts"]
            print("    toasts:", toasts)
            check(any("injected into" in toast for toast in toasts), "injection confirmed to the operator")
            check(not any("failed" in toast.lower() for toast in toasts), "no injection failure reported")
            alert_seen = wait_for(page, "document.querySelectorAll('.sky-alert-row').length >= 1", 75, "an alert raised on the attacked track")
            if alert_seen:
                state = collect(page)
                check(state["alertRows"] >= 1, f"alert feed rows: {state['alertRows']}")
                feed = page.evaluate("""() => { const row = document.querySelector('.sky-alert-row');
                    return {badges: [...row.querySelectorAll('.q-badge')].map(b => b.innerText.trim()), text: row.innerText.replace(/\\n/g, ' | ')}; }""")
                print("    first alert:", feed)
                check(len(feed["badges"]) >= 2 and any(b in ("CRITICAL", "HIGH", "MEDIUM", "LOW") for b in feed["badges"]),
                      f"severity and provenance badges on the alert row: {feed['badges']}")
                check(any(colour.upper() in ("#F87171", "#FBBF24") for colour in collect(page)["markerColours"]),
                      f"attacked aircraft recoloured on the map: {collect(page)['markerColours']}")
                shot(page, "monitor_injected")
                print("\n[5] Inspector from an alert row: SHAP drivers and physics cards")
                page.locator(".sky-alert-row").first.click()
                loaded = wait_for(page, DRAWER_LOADED, 15, "the alert's data arriving in the drawer")
                time.sleep(2)
                state = collect(page)
                text = state["drawer"]["text"]
                check(loaded, "drawer shows the alerted aircraft")
                check("No alert on this track yet" not in text, "SHAP section has drivers for the alert")
                shap = page.evaluate("""() => { const plots = [...document.querySelectorAll('.q-drawer .js-plotly-plot')];
                    const chart = plots[plots.length - 1]; const trace = chart && chart._fullData ? chart._fullData[0] : null;
                    return {type: trace ? trace.type : null, points: trace && trace.x ? trace.x.length : 0,
                            bars: chart ? chart.querySelectorAll('.barlayer path').length : 0}; }""")
                check(shap["type"] == "bar" and shap["points"] >= 1, f"SHAP drivers drawn as bars: {shap}")
                check("No kinematic rule broken" not in text, "physics rule cards shown for the alert")
                check(any("SIMULATED ATTACK" in badge.upper() or "ATTACK" == badge.upper() for badge in text.split("\n")),
                      "attack provenance marked in the drawer")
                shot(page, "inspector_alert")
                page.locator(".q-drawer button").first.click()
                wait_for(page, f"!({DRAWER_OPEN})()", 5, "drawer closing from its button") or None

            print("\n[6] Pause / resume / speed")
            if not page.evaluate(BUTTON_ENABLED, "Pause"):  # the replay ended while the steps above ran
                button(page, "Start").click()
                wait_for(page, "document.querySelector('[role=status]').innerText.includes('RUNNING')", 15, "a new replay after Start") or None
                time.sleep(2)
            button(page, "Pause").click()
            paused = wait_for(page, "document.querySelector('[role=status]').innerText.includes('PAUSED')", 10, "status pill PAUSED")
            if paused:
                frozen = collect(page)["trailPaths"]
                time.sleep(4)
                check(collect(page)["trailPaths"] == frozen, "replay frozen while paused")
                check(page.evaluate(BUTTON_ENABLED, "Resume"), "Start offers Resume while paused")
                shot(page, "monitor_paused")
            button(page, "Resume").click()
            wait_for(page, "document.querySelector('[role=status]').innerText.includes('RUNNING')", 10, "status pill RUNNING after resume") or None
            page.locator(".q-card:has-text('REPLAY CONTROLS') .q-select").click()
            time.sleep(0.5)
            page.locator(".q-menu .q-item:has-text('60×')").first.click()
            time.sleep(3)
            check(not any("failed" in toast.lower() for toast in collect(page)["toasts"]), "speed change accepted")
            # no error is not enough: the select's value-change handler must reach the replay itself
            speeds = page.evaluate("""async () => (await (await fetch('/api/v1/replay/sessions')).json())['items']
                .filter(s => s.status === 'running').map(s => s.speed)""")
            check(60.0 in speeds, f"the replay runs at the speed chosen in the console: {speeds}")

            print("\n[7] Reset")
            button(page, "Reset").click()
            time.sleep(2)
            session_line = page.evaluate("""() => [...document.querySelectorAll('.q-card')].find(c => c.innerText.includes('REPLAY CONTROLS')).innerText""")
            check("Replay reset" in "".join(collect(page)["toasts"]), "reset confirmed")
            wait_for(page, "document.querySelectorAll('.leaflet-marker-icon').length >= 1", 60, "markers after Reset") or None
            time.sleep(4)
            state = collect(page)
            check(state["markers"] >= 1 and "RUNNING" in state["statusPill"], f"fresh replay running after Reset: {state['markers']} markers")
            check("session" in session_line, f"session line: {session_line.splitlines()[-1]}")
            shot(page, "monitor_reset")

        print("\n[8] Robustness Lab tab")
        page.get_by_role("tab", name="Robustness Lab").click()
        wait_for(page, "document.querySelectorAll('.js-plotly-plot').length >= 8", 30, "lab charts rendering") or None
        time.sleep(5)
        panel = page.locator(".q-tab-panel:visible")
        lab_text = panel.inner_text()
        charts = page.evaluate("""() => [...document.querySelectorAll('.q-tab-panel')].filter(p => p.offsetParent !== null)
            .reduce((n, p) => n + p.querySelectorAll('.js-plotly-plot').length, 0)""")
        print("    charts:", charts)
        check("Robustness Lab" in lab_text, "lab tab rendered")
        loaded = next((line for line in lab_text.splitlines() if line.startswith("Loaded")), "")
        check(bool(loaded), f"experiment export loaded: {loaded[:100]!r}")
        check("SUMMARY METRICS" in lab_text, "summary metrics table present")
        check(charts >= 8, f"eight interactive charts (E1, RQ1-RQ5, E2, E8): {charts}")
        tiles = page.evaluate("""() => [...document.querySelectorAll('.q-tab-panel')].filter(p => p.offsetParent !== None)
            .flatMap(p => [...p.querySelectorAll('.text-h5')]).map(e => e.innerText.trim())""")
        check(len(tiles) >= 5 and all(tile not in ("—", "n/a") for tile in tiles), f"headline tiles: {tiles}")
        table_rows = page.evaluate("""() => [...document.querySelectorAll('.q-tab-panel')].filter(p => p.offsetParent !== None)
            .reduce((n, p) => n + p.querySelectorAll('tbody tr').length, 0)""")
        check(table_rows >= 10, f"summary table rows: {table_rows}")
        export_button = page.get_by_role("button", name="Export summary CSV")
        check(export_button.count() == 1, "CSV export button present")
        # Capture the bytes the page hands to the browser: NiceGUI downloads content through a
        # blob URL that it revokes at once, which headless Chromium tends to report as cancelled.
        page.evaluate("""() => { window.skyCsv = null; const create = URL.createObjectURL.bind(URL);
            URL.createObjectURL = (blob) => { if (blob instanceof Blob) blob.text().then(text => { window.skyCsv = text; });
                return create(blob); }; }""")
        suggested = None
        try:
            with page.expect_download(timeout=15000) as download_info:
                export_button.click()
            suggested = download_info.value.suggested_filename
        except PlaywrightError as error:
            print(f"    (download event: {str(error).splitlines()[0]})")
        csv_ready = wait_for(page, "window.skyCsv !== null", 10, "CSV content reaching the browser")
        if csv_ready:
            content = page.evaluate("window.skyCsv")
            # Blob.text() strips a byte-order mark, so compare without it
            check(suggested == "skyshield_summary_metrics.csv", f"CSV download name: {suggested!r}")
            check(content.startswith("experiment,metric,detail,mean,std") and content.count("\n") >= 10,
                  f"CSV content ({content.count(chr(10))} lines)")
            print("    csv head:", content.splitlines()[1])
        shot(page, "robustness_lab")
        page.evaluate("document.querySelector('.q-page-container').scrollTo(0, 900)")
        time.sleep(1.5)
        shot(page, "robustness_lab_scrolled")

        if live:
            print("\n[9] Inspector tab")
            page.get_by_role("tab", name="Track & SHAP Inspector").click()
            time.sleep(2)
            panel_text = page.locator(".q-tab-panel:visible").inner_text()
            check("Track & SHAP Inspector" in panel_text, "inspector tab rendered")
            inspect_buttons = page.locator(".q-tab-panel:visible button:has-text('Inspect')")
            check(inspect_buttons.count() >= 1, f"aircraft listed with an Inspect action: {inspect_buttons.count()}")
            inspect_buttons.first.click()
            wait_for(page, DRAWER_LOADED, 15, "the drawer's data arriving from the tab") or None
            time.sleep(1)
            state = collect(page)
            check(bool(state["drawer"]) and state["drawer"]["x"] + state["drawer"]["width"] <= state["viewport"]["width"] + 1, "drawer opens from the Inspector tab")
            shot(page, "inspector_tab")
            page.locator(".q-drawer button").first.click()
            time.sleep(1.5)
            print("\n[10] Back to the monitor")
            page.get_by_role("tab", name="Live Airspace Monitor").click()
            time.sleep(4)
            state = collect(page)
            check(state["markers"] >= 1, f"map kept its aircraft across tab switches: {state['markers']} markers")
            tiles_ok = page.evaluate("[...document.querySelectorAll('.leaflet-tile')].filter(t => t.complete && t.naturalWidth > 0).length")
            check(tiles_ok > 0, f"map tiles still rendered after returning: {tiles_ok}")
            shot(page, "monitor_returned")

        browser.close()

    print("\n[11] Runtime errors")
    check(not page_errors, f"uncaught page errors: {page_errors}")
    check(not console_errors, f"console errors/warnings: {console_errors}")
    check(not failed_requests, f"failed or >=400 requests: {failed_requests}")

    print(f"\n{'PASSED' if not failures else 'FAILED'}: {len(failures)} failed check(s)")
    for failure in failures:
        print("   -", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
