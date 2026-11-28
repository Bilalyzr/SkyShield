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
│   ├── geo.py            Spherical distance, bearing and destination-point helpers
│   ├── ingestion.py      Loads CSV/JSON/Parquet, validates, deduplicates, writes Parquet
│   ├── splits.py         Leakage-safe train/val/test partitioning with manifests
│   ├── features.py       Per-message kinematics, sliding windows, train-only scalers
│   ├── physics.py        Kinematic feasibility rules with cited limits
│   ├── attack_simulator.py  Four-family software attack simulator (F6)
│   ├── gnss_module.py    GNSS spoofing classifier (LOSO) and ADS-B/GNSS consistency (F5)
│   ├── adversarial_lab.py   FGSM/PGD/temporal evasion, poisoning, hardening (F7)
│   ├── fusion.py         Calibrated meta-fusion into a 0-100 risk score (F8)
│   ├── explainability.py SHAP and gradient attributions for alerts (F9)
│   ├── models/
│   │   ├── baselines.py      Random Forest and XGBoost, binary and multi-class (F3)
│   │   └── sequence_model.py LSTM autoencoder and sequence classifier (F3)
│   └── evaluation/       Reserved for the extended evaluation exports            (planned)
├── backend/              FastAPI application, persistence and replay engine
│   ├── main.py           REST + WebSocket API, app factory, mounts the console; `python -m backend.main`
│   ├── database.py       SQLite engine, session management, in-place schema alignment
│   ├── models.py         ReplaySession, Alert and TrackPoint schema
│   ├── inference_service.py  Load-once detectors; bootstraps itself on first run
│   └── replay_manager.py Async replay with live attack injection and in-process listeners
├── ui/                   NiceGUI operator console, mounted onto the FastAPI app
│   ├── console.py        The page: header, disclaimer banner, three tabs
│   ├── layout.py         Theme, per-client state, repaint pipeline, in-process API client
│   ├── map_view.py       Live Airspace Monitor: dark Leaflet map, controls, injector, alert feed
│   ├── alert_drawer.py   Track & SHAP Inspector: slide-over drawer and its tab
│   └── robustness_lab.py Robustness Lab: E1-E9 charts, headline tiles, CSV export
├── scripts/
│   ├── generate_sample_data.py   Deterministic ADS-B and GNSS sample data
│   ├── run_experiments.py        Multi-seed E1-E9 harness with artifact export
│   └── verify_console.py         Drives the console in a real Chromium (Playwright)
├── tests/                pytest suite: test_phase*.py, test_api.py, test_ui.py
├── data/                 raw/, processed/, models/ (never committed)
├── requirements.txt      Pinned dependencies
├── pytest.ini
├── .env.example
└── README.md
```

`Dockerfile` and `docker-compose.yml` follow in the packaging phase. The
contents of `data/` are never committed.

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

`ml_pipeline/ingestion.py` enforces one schema for ADS-B state vectors, in SI
units. The contract itself is fixed in `ml_pipeline/config.py`.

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

- CSV, JSON and Parquet are accepted, including OpenSky's positional `states`
  JSON document and its historical exports. Source headers are mapped onto
  canonical names through `ADSB_COLUMN_ALIASES` in `ml_pipeline/config.py`. Add
  the column names of any new dataset there.
- Timestamps may be ISO strings, naive datetimes (taken as UTC), epoch seconds
  or epoch milliseconds.
- Rows that fail structural validation are dropped and logged with a count per
  reason: malformed `icao24`, missing or invalid timestamp, missing position,
  coordinates outside their defined range.
- Optional columns the source lacks are added as NaN. Unparseable optional
  values and headings outside `[0, 360]` become NaN and are counted.
- Nothing is rejected for being physically implausible. Impossible motion must
  reach the physics rule engine, which is the component meant to flag it.
- Rows that share an aircraft identity and timestamp are deduplicated. The
  report counts how many of them contradicted the kept position.
- SkyShield adds `data_source`, `region` and `flight_date`. A missing region
  tag is derived from the position: a named region, else a 5-degree grid cell.
- Attack rows carry, in addition, `attack_type` (one of `ghost`, `drift`,
  `replay`, `icao_spoofing`) and an integer `label` (0 clean, then the attack
  families in `config.TrackLabel` order). Benign rows have `label=0` and an
  empty `attack_type`.

The Mendeley *ADS-B Message Injection Attacks Dataset* is not yet wired in: its
column names are only published inside the download. Its labels are documented
as 0 legitimate, 1 path modification, 2 ghost aircraft and 3 velocity drift. Add
its headers to the alias table and pass its attack rows as `attack_mask` once
the archive has been unpacked.

## Anti-leakage protocol

Rows are never shuffled between splits. `ml_pipeline/splits.py` always assigns
whole aircraft (`icao24`), so consecutive timestamps of one flight cannot end up
in both the training and the test set. Each strategy enforces a disjointness
rule that is asserted before any split file is written and again by the tests.

| Strategy       | Disjoint across train, validation and test | Used for                    |
| -------------- | ------------------------------------------ | --------------------------- |
| `flight`       | `icao24`                                   | In-domain experiments       |
| `cross_region` | `icao24` and `region`                      | E6, unseen regions          |
| `cross_time`   | `icao24` and `flight_date`                 | E6, unseen dates            |

Splits take 70% / 15% / 15% of rows and are deterministic for a given seed.
They are stored as Parquet next to a manifest that records the strategy, the
seed, the exclusive keys, the held-out groups, the source file hash and the
library versions. GNSS experiments use leave-one-scenario-out cross-validation.

The in-domain `flight` strategy exists because E6 measures the drop from
in-domain flights to unseen regions and dates, so an in-domain reference is
needed alongside the held-out splits.

Real aircraft fly on many days and in many regions. In the two held-out
strategies, rows of a training aircraft that fall inside a held-out region or
day would leak either the aircraft or the held-out group into the other split.
`ml_pipeline/splits.py` marks such rows as excluded instead of writing them to
any split, and the manifest records how many there are.

## Sample data, features and physics rules

**Sample data.** `scripts/generate_sample_data.py` simulates airliners
crossing the configured regions on several days, with realistic profiles
(cruise, climb, descent and coordinated turns), sensor noise, broadcast
quantisation, missing fields, duplicated messages and a few corrupt rows. It
also writes one GNSS tracking-feature record per message, with an independent
position estimate. Every row is tagged `simulated_clean`. The same seed always
produces byte-identical files. The GNSS features are plausible stand-ins, not
recordings from TEXBAT or OAKBAT.

**Features.** `ml_pipeline/features.py` compares consecutive messages of an
aircraft: inter-arrival time, Haversine displacement, position-implied ground
speed and acceleration, turn rate, vertical rate change, and the agreement
between the reported track angle and the course over the ground. Windows of 30
messages, starting every 5 messages, turn these series into 56 tabular features
and a sequence tensor for the deep detectors. Windows never span a coverage gap.
Transitions too short to compare, turn rates of slow aircraft and
altitude-derived vertical rates over short intervals are not evaluated.
Normalization is a median imputer and standard scaler fitted on the training
split only and saved with joblib.

**Physics rules.** `ml_pipeline/physics.py` compares measured motion with
limits that no aircraft of a class can exceed. It uses no learned weight. Each
broken transition is reported with its rule, observed value, limit and excess.
A continuous risk score in [0, 1] combines the rules.

| Rule                    | Transport class | Light class  |
| ----------------------- | --------------: | -----------: |
| Unreachable ground speed | 400 m/s        | 200 m/s      |
| Horizontal acceleration  | 22.47 m/s²     | 35.96 m/s²   |
| Climb rate               | 40 m/s         | 20 m/s       |
| Descent rate             | 50 m/s         | 30 m/s       |
| Turn rate                | 25.7 °/s       | 68.7 °/s     |

The acceleration and turn limits follow from the positive limit manoeuvring
load factor, 2.5 for transport-category aeroplanes (14 CFR 25.337(b)) and 3.8
for normal-category aeroplanes (14 CFR 23.337 before Amendment 23-64). The
speed limit is the maximum operating Mach number of the fastest civil jets
(14 CFR 25.1505) at the ISA tropopause plus a jet-stream tailwind (NOAA). The
vertical limits are engineering envelopes, not quoted figures. The derivation of
every limit is in the module's docstring. Normal operations stay far below all
of them.

On the clean sample data, across six seeds, no window breaks a rule.

## Robustness lab, fusion and explainability

**Adversarial lab** (`ml_pipeline/adversarial_lab.py`). FGSM and PGD evade the
LSTM sequence detector by descending the cross-entropy toward the clean class,
inside an L-inf budget and inside per-channel bounds derived from clean
training quantiles; temporal attacks (message shift, time warp) perturb the
time axis instead. Poisoning flips a configurable share of attacked training
labels to clean (capped by availability, actual rate reported). Hardening:
adversarial training regenerates PGD samples of the attacked windows against
the current model every epoch, and outlier-filtered sanitization removes
"clean"-labelled training rows that break a physics rule or exceed the clean
feature envelope in at least four features — ghosts are physically consistent
and deliberately survive it.

**Fusion** (`ml_pipeline/fusion.py`). A logistic regression over the three
evidence streams (ML anomaly score, physics risk, cross-source residual
score), post-hoc calibrated (Platt or isotonic) on held-out windows, with the
alert threshold placed tie-safely at the empirical false-alarm budget. The
operator outputs are the risk score (0-100) and the confidence (probability
margin in [0, 1]).

**Explainability** (`ml_pipeline/explainability.py`). SHAP TreeExplainer
attributions for the tabular detectors, input-gradient saliency per channel
for the LSTM, and permutation importance for the fusion components, all
rendered into operator language. `attack_mechanic_agreement` (E9) checks that
the top drivers of an attacked window are the features its attack family
actually disturbs.

**Experiment harness** (`scripts/run_experiments.py`).

```bash
python -m scripts.run_experiments --flights-per-cell 2 --days 3 --attacks-per-family 3
```

Runs E1-E9 over `config.EXPERIMENT_SEEDS` (five seeds), aggregates every
metric into mean / standard deviation / per-seed values, and writes
`data/artifacts/experiment_metrics.json` plus seven publication-ready PNG
plots. Every detector is thresholded identically at the false-alarm budget on
clean validation windows, and all reported metrics come from the untouched
test split. `--seeds`, `--output` and `--no-plots` control the run.

## Attack simulation, detectors and the GNSS module

**Attack simulator.** `ml_pipeline/attack_simulator.py` injects the four
attack families into clean (ingested) tracks, deterministically for a seed.
Ghost aircraft fly a physically consistent parallel track under a fresh
identity. Drift rewrites a suffix of the victim's own positions so the track
walks away gradually while its reported motion stays plausible. Replay
re-emits an earlier segment of the victim's track as a later continuation, so
motion becomes discontinuous. ICAO spoofing continues the victim's path under
a donor's identity, anchored after the donor's real last message. Attack
segments are anchored so they never collide with real rows on
`(icao24, timestamp)` — deduplication must never swallow an injected message.
Every attack row is tagged `simulated_attack` with its `attack_type` and
label, and every attack is described with its parameters in the returned
manifest. Because ghosts are physically consistent, they break no physics
rule: exactly the case the ML detectors exist for.

**Detectors.** `ml_pipeline/models/baselines.py` trains Random Forest and
XGBoost classifiers for binary anomaly detection and five-class attack-family
classification; metric keys follow the E1/E2 definitions in
`config.EXPERIMENTS`. `ml_pipeline/models/sequence_model.py` implements the
LSTM autoencoder (trained on clean windows only; a window's anomaly score is
its reconstruction error, thresholded to a stated false-alarm budget) and a
sequence classifier with class weighting. Checkpoints carry their
architecture and load with `weights_only=True`.

**GNSS module.** `ml_pipeline/gnss_module.py` simulates spoofing scenarios on
clean tracking records (position pull, elevated carrier power, shrinking-then-
rising pseudorange residuals, clock drift — stand-ins for TEXBAT/OAKBAT until
those batteries are wired in) and trains a spoofing classifier with
leave-one-scenario-out cross-validation. Features are centred on each
scenario's own median, because standing receiver offsets (clock bias, AGC)
mean nothing across scenarios and would otherwise decide unseen folds; the
false-alarm threshold is calibrated on clean scenarios held out of training.
`cross_source_consistency` compares ADS-B and GNSS positions message by
message and flags diverging pairs.

Initial smoke numbers (`pytest tests/test_phase2.py -s` prints them) on the
small sample, attacked with two attacks per family: binary detection at zero
false alarms with 0.60 recall (Random Forest, ROC-AUC 0.98); the autoencoder
scores attacked windows ~8.5x higher than clean ones; the GNSS classifier
reaches 0.998 ROC-AUC out-of-scenario at a 5.6% false-alarm rate, 0.8%
in serving. Ghost windows are the hardest class, as expected from their
physical consistency. These are smoke benchmarks on synthetic data, not E1
results: real numbers come from the experiment runner on the real datasets.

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
| F1  | Data Ingestion            | `ml_pipeline/ingestion.py`                                     |
| F2  | Feature Pipeline          | `ml_pipeline/features.py`                                      |
| F3  | ML & Deep Models          | `ml_pipeline/models/baselines.py`, `models/sequence_model.py`  |
| F4  | Physics Layer             | `ml_pipeline/physics.py`                                       |
| F5  | GNSS & Cross-Source       | `ml_pipeline/gnss_module.py`                                   |
| F6  | Attack Simulator          | `ml_pipeline/attack_simulator.py`                              |
| F7  | Adversarial Lab           | `ml_pipeline/adversarial_lab.py`                                 |
| F8  | Fusion & Calibration      | `ml_pipeline/fusion.py`                                          |
| F9  | Explainability & UI       | `ml_pipeline/explainability.py`, `ui/`                           |
| F10 | Reproducible Export       | `scripts/run_experiments.py`, `ml_pipeline/evaluation`           |

## API contract

| Method | Endpoint                        | Purpose                                                        |
| ------ | ------------------------------- | ---------------------------------------------------------------- |
| WS     | `/ws/stream/{session_id}`       | Stream state vectors, physics flags and fused risk scores       |
| POST   | `/api/v1/replay/start`          | Start a replay session, optionally with pre-armed attacks       |
| POST   | `/api/v1/replay/stop`           | Stop a running session                                          |
| GET    | `/api/v1/replay/sessions`      | Every session of this process, with live status and counters    |
| POST   | `/api/v1/replay/pause`         | Freeze a running session (`resume` continues it, `speed` re-paces it) |
| GET    | `/api/v1/replay/aircraft`      | Latest verdict and provenance per aircraft of a session         |
| GET    | `/api/v1/replay/attackable`    | Aircraft a live attack can still target                         |
| GET    | `/api/v1/tracks/{icao24}`       | Telemetry, kinematic derivatives and risk timeline for a track  |
| GET    | `/api/v1/tracks`               | Trajectories and latest verdicts of several aircraft at once    |
| GET    | `/api/v1/inspector/{icao24}`   | Everything the inspector drawer shows for one track             |
| GET    | `/api/v1/alerts`                | Paginated alerts, filterable by severity, attack class and provenance |
| GET    | `/api/v1/alerts/{id}/explain`   | Top SHAP attributions, triggered rules, cross-source residuals   |
| POST   | `/api/v1/simulate/attack`       | Inject a software attack into a chosen track during a demo       |
| GET    | `/api/v1/experiments/metrics`   | Versioned E1-E9 benchmark results for the Robustness Lab view    |
| GET    | `/api/v1/health`                | Banner, loaded models and a latency self-check                   |

Every response carries the `X-Skyshield-Status: non_operational_simulation_only`
header; bodies that report state embed the full banner. Alerts inherit the
strongest provenance tag inside their window, so a drift that jumps back to the
true track is still attributed to the attack that caused it.

### Serving the backend and the console

```bash
python -m backend.main              # first run bootstraps the serving models (~20 s), then serves
uvicorn backend.main:app --reload   # the same application, reloaded on every edit
```

One process serves the REST API, the WebSocket and the operator console:
open `http://127.0.0.1:8000/` for the console and `/docs` for the API reference.

The inference service loads the XGBoost detector, the hardened LSTM, the
physics engine, the fusion calibrator and a SHAP explainer once at startup;
a full single-track update (features, physics, ML, fusion) measures tens of
milliseconds, far inside the one-second budget. Live software attacks can be
armed at `replay/start` or injected on demand: `ghost`, `drift`, `replay`,
`icao_spoofing` and `pgd` (which perturbs the *reported* velocity, track and
vertical rate in the PGD direction while the position stays true — the
evasion attempt itself creates the mismatch a defender can see).

## Operator console

The console is NiceGUI mounted straight onto the FastAPI app
(`ui.run_with(app, title="SkyShield Airspace Integrity Console", dark=True)`).
The disclaimer banner sits directly under the header on every tab. Three
tabs, one page:

| Tab | What it shows |
| --- | ------------- |
| **Live Airspace Monitor** | A full-height dark Leaflet map (key-free Esri dark basemap, a radar grid underneath if tiles are unavailable) with heading-aware aircraft markers, trails that change colour with the risk (emerald, amber, red), provenance badges in each tooltip, floating Replay Controls (Start / Pause / Reset / Speed), the Live Demo Attack Injector (Ghost, Drift, Replay, ICAO Spoof, PGD; a short drift trips the physics rules within seconds) and the right-hand Live Alert Feed with severity badges and severity / provenance filters. |
| **Track & SHAP Inspector** | Click a marker or an alert row: a non-modal slide-over drawer with the risk gauge, confidence and provenance badges, the fusion breakdown (ML anomaly vs physics vs cross-source), the triggered physics rules as red cards, an altitude / ground speed / risk timeline and the top-5 SHAP drivers. It follows the replay while open. The tab itself lists every aircraft and alert of the session. |
| **Robustness Lab** | Headline tiles and eight interactive charts for E1–E9 (detector comparison, RQ1–RQ5, attack-family recall, CPU latency), the summary table and an **Export summary CSV** button. It reads `data/artifacts/experiment_metrics.json`; run `python -m scripts.run_experiments` first if the view says so. |

A five-minute demo: press **Start**; click a marker to open the inspector;
pick a target and fire **Position Drift** (Short) in the injector and watch the
aircraft turn red, the alert appear in the feed and the SHAP drivers fill in;
pause, resume, change the speed, reset; finish in the Robustness Lab.

How it stays smooth: the replay engine hands every event to each open console
tab in-process. A listener only folds the event into that tab's state and
raises a flag; a timer repaints at most eight times a second, and each painter
updates existing elements (a marker moves, a trail appends a point, a label
changes text) instead of rebuilding the page. Tab switches never lose the map
or the charts.

To verify all of it in a real Chromium — start, inspect, inject until an alert
is raised, pause, reset, lab charts, CSV download, and zero page, console or
request errors — run, with the server up:

```bash
python -m playwright install chromium                                  # once
python scripts/verify_console.py --screenshots data/artifacts/screenshots
```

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
without installing the packages. Scripts and pipeline stages are run as
`python -m <module>` from the repository root for the same reason. The browser
check of the console additionally needs Playwright's Chromium
(`python -m playwright install chromium`); the pytest suite does not.

### Generate the sample data and build the dataset

These four commands need no external dataset. They take about a minute, most of
it interpreter start-up.

```bash
python -m scripts.generate_sample_data
python -m ml_pipeline.ingestion --input data/raw/sample/adsb_tracks.parquet --output data/processed/adsb_clean.parquet
python -m ml_pipeline.splits --input data/processed/adsb_clean.parquet --output data/processed/splits
python -m ml_pipeline.features --splits data/processed/splits/flight --output data/processed/features/flight
```

| Output                                             | Contents                                                        |
| -------------------------------------------------- | --------------------------------------------------------------- |
| `data/raw/sample/adsb_tracks.parquet`              | About 159,000 rows: 150 flights, 5 regions, 6 days             |
| `data/raw/sample/gnss_features.parquet`            | One tracking record per message                                 |
| `data/raw/sample/generator_manifest.json`          | Seed, settings, counts and file hashes                          |
| `data/processed/adsb_clean.parquet`                | Canonical schema, deduplicated, every row tagged                |
| `data/processed/splits/<strategy>/`                | `train`, `val`, `test` Parquet and a `manifest.json`            |
| `data/processed/features/flight/`                  | Window tables and sequence tensors                              |
| `data/models/feature_scaler_flight.joblib`         | Fitted on the training split only                               |

Each command accepts `--help`. The generator's `--flights-per-cell`, `--days`
and `--regions` options scale the sample up or down.

To use real data instead, point `ml_pipeline.ingestion` at the CSV, JSON or
Parquet files. Rows of a source without a `data_source` column are tagged
`real_recorded`; pass `--default-data-source simulated_attack` for a file that
holds only injected attack records.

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

The system is built in the order below. Each phase ends with its tests passing.

| Phase | Scope                                                              | Exit deliverable                        | Status  |
| ----- | ------------------------------------------------------------------ | --------------------------------------- | ------- |
| 0     | Repository scaffold, pinned dependencies, configuration, guardrails | This README and `ml_pipeline/config.py` | Done    |
| 1     | Sample generator, ingestion, splits, features, physics rules       | Dataset, leakage tests, window features  | Done    |
| 2     | Attack simulator, RF/XGBoost and LSTM detectors, GNSS module       | Initial E1/E2 smoke benchmarks           | Done    |
| 3     | Adversarial lab, fusion, explainability, E1-E9 harness             | Robustness results and artifact export   | Done    |
| 4     | FastAPI backend, SQLite persistence, async replay engine           | Working API contract and live replay     | Done    |
| 5     | NiceGUI operator console (monitor, inspector, robustness lab)       | Dark-mode console verified in a browser  | Done    |
| 6     | Docker packaging, end-to-end demo                                   | Container stack                         | Planned |
