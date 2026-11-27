"""FastAPI application, REST and WebSocket API, persistence and inference services.

Register every REST and WebSocket route before mounting the NiceGUI console
with ``ui.run_with(app, mount_path="/")``: a mount at the root claims every
path that no earlier route already owns.
"""
