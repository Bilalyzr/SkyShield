# syntax=docker/dockerfile:1
# SkyShield in one image and one process: FastAPI + NiceGUI on port 8000.
#
#     docker compose up --build        # then open http://127.0.0.1:8000/
#
# Everything the server needs is installed at build time, so a started
# container downloads nothing and the stack runs offline. The build itself
# needs PyPI and the PyTorch CPU index (see requirements.txt).

# ---- dependencies: a virtual environment that is copied into the runtime image
FROM python:3.12-slim AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
COPY requirements.txt /tmp/requirements.txt
# pip's download cache lives in a build cache, never in a layer.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --requirement /tmp/requirements.txt \
 # XGBoost declares NVIDIA's NCCL library on Linux for GPU-distributed training.
 # SkyShield trains on CPUs and never loads it; left in, it is 417 MB in every
 # image. The training round-trip proves that removing it costs nothing.
 && pip uninstall --yes nvidia-nccl-cu12 \
 && python -c "import torch, xgboost; xgboost.XGBRegressor(n_estimators=2, tree_method='hist').fit([[0.0], [1.0]], [0, 1]); print('torch', torch.__version__, 'xgboost', xgboost.__version__)"

# ---- runtime: no compilers, no package cache, no root
FROM python:3.12-slim AS runtime
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    SKYSHIELD_DATA_DIR=/app/data

# OpenMP runtime: XGBoost's and PyTorch's CPU kernels load it at run time
RUN apt-get update \
 && apt-get install --yes --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin skyshield \
 && mkdir -p /app/data /var/lib/skyshield \
 && chown skyshield:skyshield /app/data /var/lib/skyshield
WORKDIR /app
COPY --chown=skyshield:skyshield pytest.ini pytest.ini
COPY --chown=skyshield:skyshield ml_pipeline ml_pipeline
COPY --chown=skyshield:skyshield backend backend
COPY --chown=skyshield:skyshield ui ui
COPY --chown=skyshield:skyshield scripts scripts
COPY --chown=skyshield:skyshield tests tests
# the suite verifies the build contract from these three files (see .dockerignore)
COPY --chown=skyshield:skyshield Dockerfile docker-compose.yml .dockerignore ./

USER skyshield
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=5 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"]
# the entry point explains a missing write permission before the server fails on it
ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
CMD ["python", "-m", "backend.main"]
