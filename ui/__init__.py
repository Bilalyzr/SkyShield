"""NiceGUI dark-mode ATC operator console, mounted onto the FastAPI application.

Modules import NiceGUI's element API as ``from nicegui import ui``. Import
siblings with relative imports (``from .layout import ...``) so that this
package's own name and NiceGUI's ``ui`` module are never confused.

- ``layout.py``: theme tokens, the persistent disclaimer banner, per-client state
- ``map_view.py``: the Live Airspace Monitor (dark Leaflet radar, replay controls,
  attack injector, alert feed)
- ``alert_drawer.py``: the slide-over Track & SHAP Inspector
- ``robustness_lab.py``: E1-E9 charts and the CSV export
- ``console.py``: page assembly and :func:`mount` (called by ``backend.main``)
"""
