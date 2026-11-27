# SkyShield

**Adversarially Robust, Multi-Source Integrity Engine for ADS-B and GNSS Data**

> [!WARNING]
> **SkyShield Research Prototype — Non-Operational / Simulation Only**
>
> SkyShield is academic research software for evaluating and hardening
> detectors of adversarial attacks on aviation surveillance data. It is not a
> certified aviation safety system and must not be used operationally.

SkyShield fuses statistical and deep sequence anomaly detectors, deterministic
physics-consistency checks and cross-source ADS-B/GNSS verification into a
single calibrated risk score per aircraft track. Its distinguishing capability
is an integrated offline robustness lab that stress-tests every detector
against adaptive adversarial perturbations and data poisoning, hardens the
models, and surfaces explainable alerts in an operator console.

The project follows the SkyShield Product Requirements Document (PRD) v1.1.
Every requirement, research question and experiment listed below comes from it.
The stack is 100% Python: there is no Node.js, npm or JavaScript build step.

## How it works

SkyShield separates model stress-testing from live inference through two coupled
pipelines. The offline lab produces hardened, versioned models. The serving
pipeline ingests telemetry and streams explainable alerts to the console.

```
               OFFLINE ROBUSTNESS & TRAINING LAB
 clean tracks --> attack simulator --> adversarial and poisoning lab
                          |                      |
                          +------> training <----+   --> hardened, versioned models
                                      |
 - - - - - - - - - - - - - - - - - - - | - - - - - - - - - - - - - - - - - -
           NEAR-REAL-TIME DETECTION & SERVING
                                      v
 OpenSky / Mendeley / replay feed --> 1. ingestion and schema validation
 GNSS features (TEXBAT / OAKBAT) --> 2. sliding-window feature engine
                                      |
          +---------------------------+---------------------------+
          v                           v                           v
   3A. physics rules      3B. cross-source check      3C. ML and deep detectors
          |                     (ADS-B vs GNSS)                        |
          +---------------------------+---------------------------+
                                      v
                   4. score fusion and calibration  --> risk score + confidence
                                      |
                 5. SHAP engine         6. alert persistence (SQLite + Parquet)
                                      |
                   7. FastAPI REST and WebSocket API
                                      v
                   8. NiceGUI operator console (map, alerts, robustness lab)
```

## Repository layout

Run every command from the repository root. Packages are imported directly from
the checkout, so there is nothing to install besides the dependencies.

```
.
├── ml_pipeline/          Offline lab and detection logic
│   ├── config.py         Data contract, provenance, seeds, split policy, E1-E9 catalogue
│   ├── ingestion/        Schema validation and CSV/JSON/Parquet loading          (planned)
│   ├── splits/           Leakage-safe partitioning by aircraft, region and day   (planned)
│   ├── features/         Sliding-window kinematic and message-timing features    (planned)
│   ├── physics/          Deterministic kinematic feasibility rules               (planned)
│   ├── models/           Random Forest, XGBoost and sequence detectors            (planned)
│   ├── gnss/             GNSS spoofing classifier and cross-source consistency   (planned)
│   ├── attacks/          Ghost, drift, replay and ICAO24 spoofing simulator      (planned)
│   ├── adversarial/      FGSM, PGD and temporal attacks, poisoning, hardening    (planned)
│   ├── fusion/           Calibrated risk-score fusion                             (planned)
│   ├── explainability/   SHAP attributions                                        (planned)
│   └── evaluation/       E1-E9 runner and artifact export                         (planned)
├── backend/              FastAPI application: api/, db/, schemas/, services/     (planned)
├── ui/                   NiceGUI console: layout, map view, alert drawer,
│                         robustness lab                                           (planned)
├── scripts/              `python -m scripts.<name>` entry points
├── tests/                pytest suite
├── data/                 raw/, processed/splits/, experiments/, models/
├── requirements.txt      Pinned dependencies
├── pytest.ini
├── .env.example
└── README.md
```

`Dockerfile` and `docker-compose.yml` are added together with the server entry
point. The contents of `data/` are never committed.

## Safety, legal and provenance guardrails

These rules are non-negotiable. They bind every dataset, model, API response
and screen.

1. **Zero radio-frequency transmission.** Spoofing or jamming aviation
   frequencies is illegal and endangers flight safety. All attack generation is
   software simulation over recorded or synthetic data. This repository contains
   no code that drives a radio and no live network-attack tooling. Any optional
   RTL-SDR hardware must operate strictly receive-only.
2. **Explicit synthetic-data provenance.** Every stored record, API response
   and console badge carries a `data_source` tag, so that synthetic incidents
   are never mistaken for real airspace events.
3. **Responsible release.** This README states the defensive evaluation scope.
   The repository omits weaponised RF scripts and live transmission helpers.
4. **Non-operational prototype.** Every document, export and dashboard header
   states that SkyShield is an academic research prototype, not a certified
   aviation safety system.

| `data_source`          | Meaning                                                | Produced by                        |
| ---------------------- | ------------------------------------------------------ | ---------------------------------- |
| `real_recorded`        | Captured from real airspace or a public test battery   | OpenSky, Mendeley, TEXBAT, OAKBAT  |
| `simulated_clean`      | Benign synthetic flight                                | Sample data generator              |
| `simulated_attack`     | Attack injected by the software attack simulator (F6)  | `ml_pipeline/attacks`              |
| `adversarial_perturbed`| Sample crafted by the adversarial or poisoning lab (F7)| `ml_pipeline/adversarial`          |

`simulated_clean` is an addition to the PRD's three tags. The synthetic flight
generator needs an honest label for benign tracks, which are neither real
recordings nor attacks.

## Data contract

Ingestion enforces one schema for ADS-B state vectors, in SI units. The module
that implements the contract arrives in build step 1; the contract itself is
fixed in `ml_pipeline/config.py`.

| Column          | Type          | Unit                  | Required |
| --------------- | ------------- | --------------------- | -------- |
| `icao24`        | string        | 6 lowercase hex digits| yes      |
| `timestamp`     | UTC datetime  |                       | yes      |
| `latitude`      | float         | degrees, WGS-84       | yes      |
| `longitude`     | float         | degrees, WGS-84       | yes      |
| `altitude`      | float         | metres, barometric    | no       |
| `velocity`      | float         | m/s, ground speed     | no       |
| `heading`       | float         | degrees true          | no       |
| `vertical_rate` | float         | m/s                   | no       |

- CSV, JSON and Parquet are accepted. Source headers are mapped onto canonical
  names through `ADSB_COLUMN_ALIASES` in `ml_pipeline/config.py`, which covers
  OpenSky's exports. Add the column names of any new dataset there.
- Rows that fail structural validation are dropped and logged: malformed
  `icao24`, missing or invalid timestamp, missing position, coordinates or
  heading outside their defined range.
- Nothing is rejected for being physically implausible. Impossible motion must
  reach the physics rule engine, which is the component meant to flag it.
- Missing optional fields are kept as NaN for the feature engine to handle.
- SkyShield adds `data_source`, `region`, `flight_date` and, where the source
  provides attack labels, `label`.

## Anti-leakage protocol

Rows are never shuffled between splits. Splitting always assigns whole aircraft
(`icao24`), so consecutive timestamps of one flight cannot end up in both the
training and the test set. Each strategy enforces a disjointness rule that the
tests assert on every split manifest that is written. The policy is fixed in
`ml_pipeline/config.py`; the splitter and its tests arrive in build step 1.

| Strategy       | Disjoint across train, validation and test | Used for                    |
| -------------- | ------------------------------------------ | --------------------------- |
| `flight`       | `icao24`                                   | In-domain experiments       |
| `cross_region` | `icao24` and `region`                      | E6, unseen regions          |
| `cross_time`   | `icao24` and `flight_date`                 | E6, unseen dates            |

Splits take 70% / 15% / 15% of flight groups and are deterministic for a given
seed. They are stored as Parquet next to a manifest that records the strategy,
the seed, the exclusive key sets and the library versions. GNSS experiments use
leave-one-scenario-out cross-validation.

The in-domain `flight` strategy exists because E6 measures the drop from
in-domain flights to unseen regions and dates, so an in-domain reference is
needed alongside the held-out splits.

## Evaluation plan

Every quantitative experiment runs across several seeds and reports a mean and
a standard deviation.

| Exp | Name                      | Answers | Primary metrics                                                  |
| --- | ------------------------- | ------- | ---------------------------------------------------------------- |
| E1  | Baseline Comparison       |         | Precision, recall, macro/weighted F1, detection rate, false-alarm rate, ROC-AUC, PR-AUC |
| E2  | Attack-Type Breakdown     |         | Per-class recall, normalised confusion matrix                    |
| E3  | Adaptive Adversary        | RQ1     | Clean vs. attacked recall, attack success rate against budget ε  |
| E4  | Physics Layer Ablation    | RQ2     | Detection recall and FAR with and without physics checks         |
| E5  | Adversarial Training      | RQ3     | Robust accuracy, clean-accuracy trade-off, training overhead      |
| E6  | Cross-Region / Time       | RQ4     | F1 and PR-AUC drop on unseen regions and dates                    |
| E7  | Poisoning & Sanitization  | RQ5     | Detection degradation at 1%, 5% and 10% poison, with and without sanitization |
| E8  | System Latency            |         | Per-update latency, throughput, peak RAM and CPU                 |
| E9  | Explanation Sanity        |         | Alignment of top SHAP features with the injected attack          |

## Requirements traceability

| ID  | Feature area              | Lives in                                                        |
| --- | ------------------------- | ---------------------------------------------------------------- |
| F1  | Data Ingestion            | `ml_pipeline/ingestion`                                         |
| F2  | Feature Pipeline          | `ml_pipeline/features`                                          |
| F3  | ML & Deep Models          | `ml_pipeline/models`                                            |
| F4  | Physics Layer             | `ml_pipeline/physics`                                           |
| F5  | GNSS & Cross-Source       | `ml_pipeline/gnss`                                              |
| F6  | Attack Simulator          | `ml_pipeline/attacks`                                           |
| F7  | Adversarial Lab           | `ml_pipeline/adversarial`                                       |
| F8  | Fusion & Calibration      | `ml_pipeline/fusion`                                            |
| F9  | Explainability & UI       | `ml_pipeline/explainability`, `ui/`                             |
| F10 | Reproducible Export       | `ml_pipeline/evaluation`, `scripts/`                            |

## API contract

| Method | Endpoint                        | Purpose                                                        |
| ------ | ------------------------------- | ---------------------------------------------------------------- |
| WS     | `/ws/stream/{session_id}`       | Stream state vectors, physics flags and fused risk scores       |
| POST   | `/api/v1/replay/start`          | Start a recorded replay session with optional attack injection  |
| GET    | `/api/v1/tracks/{icao24}`       | Telemetry, kinematic derivatives and risk timeline for a track  |
| GET    | `/api/v1/alerts`                | Paginated alerts, filterable by severity, attack class and provenance |
| GET    | `/api/v1/alerts/{id}/explain`   | Top SHAP attributions, triggered rules, cross-source residuals   |
| POST   | `/api/v1/simulate/attack`       | Inject a software attack into a chosen track during a demo       |
| GET    | `/api/v1/experiments/metrics`   | Versioned E1-E9 benchmark results for the Robustness Lab view    |

## Getting started

You need a 64-bit Python 3.11, 3.12 or 3.13 interpreter.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux

python -m pip install -r requirements.txt
python -m pytest
```

`pytest.ini` puts the repository root on the import path, so the suite runs
without installing the packages. Scripts are run as `python -m scripts.<name>`
from the repository root for the same reason.

Python 3.11 is the oldest supported version. The newest releases of NumPy,
SciPy, XGBoost and SHAP require 3.12 or later, so those four are pinned to
their last releases that still support 3.11. Python 3.12 or 3.13 is the better
choice for day-to-day work.

## Configuration

Copy `.env.example` to `.env` to change runtime settings. Environment variables
take precedence over the file, and every setting has a working default.

| Variable                 | Default            | Purpose                               |
| ------------------------ | ------------------ | -------------------------------------- |
| `SKYSHIELD_HOST`         | `127.0.0.1`        | Bind address of the server            |
| `SKYSHIELD_PORT`         | `8000`             | Port of the server                    |
| `SKYSHIELD_LOG_LEVEL`    | `INFO`             | Logging verbosity                     |
| `SKYSHIELD_DATA_DIR`     | `data/` in the repository | Root of all data and artifacts   |
| `SKYSHIELD_DATABASE_URL` | `skyshield.db` in the data directory | Alert store URL        |
| `SKYSHIELD_RELOAD`       | `false`            | Auto-reload the server on code changes|

Everything else that must not drift between components is centralised in
`ml_pipeline/config.py`: the data contract, provenance tags, regions, split
policy, seeds, latency budget, false-alarm operating point and the experiment
catalogue.

## Build roadmap

The system is built in the order below. Each step ends with its tests passing.

| Step | Scope                                                              | Exit deliverable                        |
| ---- | ------------------------------------------------------------------ | --------------------------------------- |
| 0    | Repository scaffold, pinned dependencies, configuration, guardrails | This README and `ml_pipeline/config.py` |
| 1    | Sample data generator, ingestion, Parquet persistence, splits      | Generated dataset and passing leakage tests |
| 2    | Sliding-window features, physics rule engine                       | Feature windows and flagged rules        |
| 3    | Attack simulator, detector training, E1 and E2                     | Baseline benchmark                      |
| 4    | Adversarial and poisoning lab, hardening, E3 to E5 and E7          | Robustness results                      |
| 5    | GNSS module and cross-source consistency                           | F5                                     |
| 6    | Fusion, SHAP, E6 and E8 to E9, artifact export                     | Calibrated scores and E1-E9 exports     |
| 7    | FastAPI backend, replay manager, SQLite, inference service         | Working API contract                    |
| 8    | NiceGUI console, Docker packaging, end-to-end demo                 | Console and container stack             |
