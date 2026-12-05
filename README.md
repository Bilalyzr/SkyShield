<!-- ============================================================
     SKYSHIELD · PROJECT HEADER
     ============================================================ -->

<div align="center">

# ✈️ SkyShield

**Adversarially Robust ADS-B & GNSS Spoofing Detection System with Real-Time Tactical ATC Radar Simulation.**

> **RESEARCH PROTOTYPE · NON-OPERATIONAL · SIMULATION ONLY** — Zero RF transmission; all attack traffic is software-simulated over synthetic or recorded datasets.

[![Build](https://img.shields.io/github/actions/workflow/status/Bilalyzr/SkyShield/ci.yml?branch=main&label=CI)](https://github.com/Bilalyzr/SkyShield/actions)
[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](backend/main.py)
[![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#-contributing)

[**Documentation**](docs/cards/model_card.md) · [**Data Card**](docs/cards/data_card.md) · [**Report Bug**](https://github.com/Bilalyzr/SkyShield/issues/new?labels=bug) · [**Request Feature**](https://github.com/Bilalyzr/SkyShield/issues/new?labels=enhancement)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Architecture](#-architecture)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Environment Variables](#environment-variables)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Testing](#-testing)
- [Deployment](#-deployment)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)
- [Acknowledgments](#-acknowledgments)

---

## 🔍 Overview

### The Problem
Automatic Dependent Surveillance–Broadcast (ADS-B) and GNSS navigation broadcasts are unauthenticated and unencrypted, leaving air traffic surveillance vulnerable to ghost aircraft injection, gradual trajectory drift, replay attacks, and ICAO identity spoofing. Meanwhile, standalone machine learning detectors can be evaded by gradient-based adversarial perturbations (FGSM/PGD) and poisoned training data.

### The Solution
**SkyShield** pairs a reproducible offline **Adversarial Robustness Lab (Experiments E1–E9)** with a near-real-time **FastAPI + React ATC/SOC Simulation Console**. It fuses supervised/unsupervised ML detectors (XGBoost, LightGBM, Random Forest, LSTM & Transformer Autoencoders, and a PGD-hardened Sequence Classifier) with deterministic kinematic/envelope physics rules and calibrated isotonic fusion, backed by SHAP explainability.

### Impact / Results (5-Seed Benchmark)
- ⚡ Mean single-track CPU inference latency: **141.8 ms** (strictly under the **1,000 ms** budget)
- 🛡️ Fusion + Physics detection recall (**E4**): **75.0%** (`XGBoost` E1 ROC-AUC: **0.843**)
- ⚔️ PGD Adversarial Hardening (**E5**): improved robust accuracy from **35.4% → 59.9%**
- 🔍 SHAP Attack-Mechanic Agreement (**E9**): **100.0%** across all evaluated seeds
- ✅ Verified by **250 automated tests** across 8 validation layers (anti-leakage splits to Docker deployment)

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🛰️ **Tactical PPI Radar Scope** | React + Leaflet dark radar scope with rotating phosphor sweep, 360° compass rose, 5 TMA sectors (`EGLL`, `EDDF`, `KJFK`, `OMDB`, `WSSS`), navigation fixes, 60s velocity vectors, and cursor `BRG/RNG` HUD |
| 🧠 **Hybrid ML + Physics Fusion** | Combines `BaseDetector` registry models (XGBoost, LightGBM, Random Forest, LSTM/Transformer Autoencoders) with deterministic kinematic rules (`position_jump`, speed, altitude, vertical-rate) via isotonic calibration |
| ⚡ **Live Threat Scenario Injector** | Inject software-simulated `drift`, `ghost`, `replay`, `icao_spoofing`, and `pgd` attacks into live WebSocket replay streams |
| 🔬 **Adversarial Robustness Lab (E1–E9)** | Automated multi-seed evaluation harness with FGSM/PGD evasion, physics ablation, adversarial hardening, label-flip poisoning, paired Wilcoxon significance tests, and MLflow + DVC tracking |
| 📊 **SHAP + Cross-Source Explainability** | `GET /api/v1/alerts/{id}/explain` returns top-5 SHAP feature drivers, triggered physics rules, and ADS-B/GNSS cross-source residuals |
| 📜 **SOC Threat Log & CSV Export** | Filterable alert triage table by severity (`critical`, `elevated`, `normal`), attack family, and data provenance (`real_recorded`, `simulated_clean`, `simulated_attack`, `adversarial_perturbed`) |

---

## 🛠 Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, TypeScript, Tailwind CSS, Leaflet, Recharts, Vite |
| **Backend & Streaming** | FastAPI, Uvicorn, WebSockets, SQLAlchemy, Pydantic v2, NiceGUI (legacy fallback) |
| **ML & Explainability** | PyTorch, XGBoost, LightGBM, scikit-learn, SHAP, SciPy, NumPy, Pandas, PyArrow |
| **MLOps & Versioning** | MLflow (SQLite tracking), DVC (`dvc.yaml` pipeline), GitHub Actions CI |
| **Database** | SQLite (default research store) · PostgreSQL 16 (documented production path) |
| **Testing & Containers** | pytest (250 tests), Playwright, Docker & Docker Compose, Nginx |

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[Sample Generator / Real ADS-B & GNSS] --> B[Anti-Leakage Splits & 56 Window Features]
    B --> C[Offline Lab E1-E9 + MLflow / DVC]
    C --> D[Serving Artifacts: XGBoost + Hardened LSTM + Fusion]
    E[ReplayManager / Live Stream] --> F[InferenceService: Physics + ML + SHAP]
    F --> G[(SQLite / PostgreSQL Alert Store)]
    F -->|WebSocket + REST| H[React ATC Radar & SOC Console]
```

**Key design decisions:**
- **Why hybrid ML + deterministic physics?** Pure gradient-based models are vulnerable to FGSM/PGD evasion (`E3`), whereas deterministic kinematic rules cannot be perturbed by gradient attacks and reduce false alarms (`E4`).
- **Why `BaseDetector` + `DETECTOR_REGISTRY`?** Decouples serving infrastructure (`InferenceService`) from model architectures so tabular baselines (XGBoost, LightGBM, RF) and deep sequence models (LSTM/Transformer Autoencoders) are swappable via `serving/manifest.json`.
- **Why anti-leakage flight/region/time splits?** Ensures zero `icao24` overlap across `train`, `val`, and `test`, preventing inflated evaluation metrics from shared aircraft trajectories.

---

## 🚀 Getting Started

### Prerequisites

- [Python](https://www.python.org/) `3.11` – `3.13`
- [Node.js](https://nodejs.org/) `>= 20.x` (for the React ATC console)
- [Docker](https://www.docker.com/) `>= 24.x` (optional, for containerized deployment)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Bilalyzr/SkyShield.git
cd SkyShield

# 2. Create a Python virtual environment and install dependencies
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt

# 3. Set up environment variables
cp .env.example .env

# 4. Bootstrap sample data, splits, features, and serving models
python scripts/run_all.py bootstrap

# 5. Start the FastAPI backend (port 8000)
python scripts/run_all.py serve

# 6. In a second terminal, start the React ATC Radar Console (port 5173)
cd frontend
npm install
npm run dev
```

Open the React ATC Console at `http://127.0.0.1:5173/` (API docs at `http://127.0.0.1:8000/docs`).

**Or with Docker Compose (Backend + Nginx React Frontend):**

```bash
docker compose up --build
```

Then open `http://127.0.0.1:3000/`.

### Environment Variables

| Variable | Description | Required | Default |
|---|---|:---:|---|
| `SKYSHIELD_HOST` | Backend bind address | ❌ | `127.0.0.1` |
| `SKYSHIELD_PORT` | Backend server port | ❌ | `8000` |
| `SKYSHIELD_DATA_DIR` | Root directory for `raw/`, `processed/`, `models/`, `artifacts/` | ❌ | `./data` |
| `SKYSHIELD_DATABASE_URL` | SQLAlchemy URL (SQLite default; PostgreSQL supported) | ❌ | `sqlite:///./data/skyshield.db` |
| `SKYSHIELD_LOG_LEVEL` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | ❌ | `INFO` |
| `SKYSHIELD_RELOAD` | Auto-reload backend on code changes (dev only) | ❌ | `false` |

> ⚠️ Never commit `.env` files with credentials. Use [`.env.example`](.env.example) as the reference.

---

## 💻 Usage

### Run Reproducible Experiments (E1–E9) & MLflow UI

```bash
# Run all 5 seeds, generate experiment_metrics.json, plots, and MLflow runs
python scripts/run_all.py experiments

# Launch MLflow UI to inspect logged runs and serving artifacts
mlflow ui --backend-store-uri sqlite:///data/artifacts/mlruns.db --port 5001

# Inspect or reproduce the DVC pipeline
dvc dag
dvc repro
```

### API Example — Explain an Alert

```bash
curl http://127.0.0.1:8000/api/v1/alerts/1/explain
```

**Response (abbreviated):**

```json
{
  "banner": "SkyShield Research Prototype — Non-Operational / Simulation Only",
  "alert": { "id": 1, "icao24": "128b33", "risk_score": 84.2, "severity": "critical", "attack_type": "drift" },
  "physics_violations": ["position_jump"],
  "shap_drivers": [{ "rank": 1, "feature": "implied_speed_ratio_max", "description": "Max implied-to-reported speed ratio", "value": 1.42 }],
  "cross_source_residual": {
    "score": 0.0,
    "interpretation": "ADS-B and GNSS positions consistent",
    "unit": "normalised 0-1 (1 = 1000 m divergence)"
  }
}
```

---

## 📁 Project Structure

```
SkyShield/
├── .github/workflows/    # GitHub Actions CI (anti-leakage + full suite)
├── backend/              # FastAPI app, ReplayManager, InferenceService, ORM models
├── docs/
│   ├── cards/            # Model Card & Data Card (TEXBAT/OAKBAT justification)
│   ├── slides/           # Viva slide deck structure & demo recording guide
│   └── thesis/           # 9-chapter thesis outline
├── frontend/             # React + TypeScript + Tailwind + Leaflet ATC Radar UI
├── ml_pipeline/          # Ingestion, splits, 56 features, physics, fusion, SHAP, GNSS
│   └── models/           # BaseDetector, DETECTOR_REGISTRY, RF/XGB/LGBM, LSTM & Transformer AE
├── scripts/              # run_all.py, run_experiments.py (E1-E9), generate_sample_data.py
├── tests/                # 8-layer pytest suite (250 tests)
├── ui/                   # Mounted NiceGUI console fallback
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── dvc.yaml              # DVC pipeline (bootstrap -> train_serving -> experiments)
└── requirements.txt
```

---

## 🧪 Testing

```bash
# Run the full 8-layer test suite (250 tests)
python -m pytest tests/ -q --tb=short

# Run targeted layers
python -m pytest tests/test_01_data_and_splits.py -q    # Anti-leakage splits & ingestion
python -m pytest tests/test_03_models_and_attacks.py -q # Baselines, Transformer AE & GNSS
python -m pytest tests/test_06_backend_api_ws.py -q     # FastAPI REST & WebSocket stream

# Frontend TypeScript & Vite production build check
cd frontend && npm run build
```

---

## 📦 Deployment

- **Containerized Stack**: Multi-stage [Dockerfile](Dockerfile) (CPU-only PyTorch, non-root `skyshield` user, read-only root filesystem) paired with an Nginx React frontend via [docker-compose.yml](docker-compose.yml).
- **Database Scaling**: Uses SQLite by default (`skyshield-state` named volume) with a documented PostgreSQL 16 service path in [docker-compose.yml](docker-compose.yml) and [`.env.example`](.env.example).
- **CI Pipeline**: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs Layer 1 anti-leakage and Layer 2 physics tests on every push/PR, and the full 250-test suite on `main`.

---

## 🗺 Roadmap

- [x] Dual-pipeline ADS-B & GNSS anomaly detection (`E1–E9`)
- [x] `BaseDetector` registry, `TransformerAutoencoder`, and `LightGBM` baseline
- [x] Wilcoxon signed-rank statistical tests, MLflow tracking, and DVC pipeline
- [x] Tactical PPI React ATC Radar & SOC Console with live attack injection
- [ ] Real TEXBAT / OAKBAT GNSS hardware dataset evaluation
- [ ] Live external ADS-B feed adapter (`adsb.fi` / OpenSky / local `readsb` SDR)

---

## 🤝 Contributing

Contributions are welcome! Here's how:

1. Fork the project
2. Create your feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes using [Conventional Commits](https://www.conventionalcommits.org/): `git commit -m "feat: add amazing feature"`
4. Push to the branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

---

## 📄 License

Academic & Research Prototype (`RESEARCH PROTOTYPE · NON-OPERATIONAL · SIMULATION ONLY`). See repository documentation for usage terms.

---

## 📬 Contact

**Project Maintainer** — GitHub: [@Bilalyzr](https://github.com/Bilalyzr)

Project Link: [https://github.com/Bilalyzr/SkyShield](https://github.com/Bilalyzr/SkyShield)

---

## 🙏 Acknowledgments

- [OpenSky Network](https://opensky-network.org/) & [UT Austin Radionavigation Lab (TEXBAT)](https://radionavigationlab.ae.utexas.edu/) / [OAKBAT](https://github.com/oakbat) for open aviation & GNSS research schemas
- [FastAPI](https://fastapi.tiangolo.com/), [PyTorch](https://pytorch.org/), [XGBoost](https://xgboost.ai/), [LightGBM](https://lightgbm.readthedocs.io/), [SHAP](https://shap.readthedocs.io/), and [Leaflet](https://leafletjs.com/)

<div align="center">

⭐ **If you found this useful, consider giving it a star!** ⭐

</div>
