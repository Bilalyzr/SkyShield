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
The backend and ML pipeline are 100% Python, paired with a React + TypeScript
ATC & Aviation SOC console in `frontend/` (and the legacy NiceGUI console in `ui/`).

> [!TIP]
> **See it running locally** (Terminal 1: `uvicorn backend.main:app --reload`,
> Terminal 2: `cd frontend && npm run dev`, then open <http://127.0.0.1:5173/>),
> or launch the full stack in **one command with Docker**:
> `docker compose up --build` and open <http://127.0.0.1:3000/>. The
> [Quickstart](#quickstart) has both paths step by step.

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
                                      |
                   8. React + TypeScript ATC & Aviation SOC console
                      (live radar, SHAP inspector, threat log, E1-E9 lab)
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
│   ├── datasets.py       Real-data folders (OpenSky, Mendeley, TEXBAT, OAKBAT): discovery, import, survey
│   ├── splits.py         Leakage-safe train/val/test partitioning with manifests
│   ├── features.py       Per-message kinematics, sliding windows, train-only scalers
│   ├── physics.py        Kinematic feasibility rules with cited limits
│   ├── attack_simulator.py  Four-family software attack simulator (F6)
│   ├── gnss_module.py    GNSS spoofing classifier (LOSO) and ADS-B/GNSS consistency (F5)
│   ├── adversarial_lab.py   FGSM/PGD/temporal evasion, poisoning, hardening (F7)
│   ├── fusion.py         Calibrated meta-fusion into a 0-100 risk score (F8)
│   ├── explainability.py SHAP and gradient attributions for alerts (F9)
│   └── models/
│       ├── baselines.py      Random Forest and XGBoost, binary and multi-class (F3)
│       └── sequence_model.py LSTM autoencoder and sequence classifier (F3)
├── backend/              FastAPI application, persistence and replay engine
│   ├── main.py           REST + WebSocket API, app factory, mounts the console; `python -m backend.main`
│   ├── database.py       SQLite engine, session management, in-place schema alignment
│   ├── models.py         ReplaySession, Alert and TrackPoint schema
│   ├── inference_service.py  Load-once detectors; bootstraps itself on first run
│   └── replay_manager.py Async replay with live attack injection and in-process listeners
├── frontend/             React + TypeScript ATC & Aviation SOC Command Console
│   ├── src/              RadarView, InspectorDrawer, ThreatLogView, RobustnessLabView
│   ├── Dockerfile        Multi-stage Node Vite build -> Nginx reverse proxy
│   ├── nginx.conf        Serves static UI + proxies /api/ and /ws/ to backend:8000
│   └── vite.config.ts    Dev server on :5173 with /api and /ws proxy to :8000
├── ui/                   Legacy NiceGUI operator console (kept for test_07 compatibility)
│   ├── console.py        The page: header, disclaimer banner, three tabs
│   ├── layout.py         Theme, per-client state, repaint pipeline, in-process API client
│   ├── map_view.py       Live Airspace Monitor: dark Leaflet map, controls, injector, alert feed
│   ├── alert_drawer.py   Track & SHAP Inspector: slide-over drawer and its tab
│   └── robustness_lab.py Robustness Lab: E1-E9 charts, headline tiles, CSV export
├── scripts/
│   ├── run_all.py               bootstrap / experiments / test / serve, on the host or with --docker
│   ├── generate_sample_data.py  Deterministic ADS-B and GNSS sample data
│   ├── run_experiments.py       Multi-seed E1-E9 harness with artifact export
│   ├── docker_entrypoint.py     Checks the container's mounts, then runs its command
│   └── verify_console.py        Drives the console in a real Chromium (Playwright)
├── tests/                Seven-layer pytest suite (test_01-07), its deployment contract (test_08), fixtures and builders
├── data/                 raw/, processed/, models/, artifacts/ and the alert store (never committed)
├── Dockerfile            Multi-stage Python backend image: FastAPI on port 8000
├── docker-compose.yml    Runs backend (FastAPI :8000) + frontend (React/Nginx :3000)
├── .dockerignore
├── requirements.txt          Pinned dependencies
├── requirements-verify.txt   requirements.txt plus Playwright, for verify_console.py only
├── pytest.ini
├── .env.example
└── README.md
```

The contents of `data/` are never committed. The container image contains only
the code and its dependencies; it mounts `./data` and keeps the SQLite alert
store on a named volume.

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
| `simulated_attack`     | Attack injected in software: by the attack simulator, or by a dataset's authors | `ml_pipeline/attack_simulator.py`; the Mendeley dataset's injected rows |
| `adversarial_perturbed`| Sample crafted by the adversarial or poisoning lab (F7)| `ml_pipeline/adversarial_lab.py`   |

`simulated_clean` is an addition to the PRD's three tags. The synthetic flight
generator needs an honest label for benign tracks, which are neither real
recordings nor attacks. The label is never taken from a file or a folder name:
`ml_pipeline/datasets.py` tags whatever was *recorded* as `real_recorded` and
whatever a dataset's authors *injected* as `simulated_attack`.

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
- Timestamps may be ISO strings, naive datetimes (taken as UTC) or epoch
  seconds, milliseconds, microseconds or nanoseconds (chosen by magnitude).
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

The Mendeley *ADS-B Message Injection Attacks Dataset* mixes recorded and
injected messages in one file. `ml_pipeline/datasets.py` splits it through the
dataset's label column (0 legitimate, 1 path modification, 2 ghost aircraft,
3 velocity drift) and reports what it did; the details, the mapping and the
other three sources are in [Running real data](#running-real-data).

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
recordings from TEXBAT or OAKBAT; extracted recordings go through
`ml_pipeline/datasets.py` (see [Running real data](#running-real-data)).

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
python scripts/run_all.py experiments        # or: python -m scripts.run_experiments
python -m scripts.run_experiments --flights-per-cell 2 --days 3 --attacks-per-family 3
```

Runs E1-E9 over `config.EXPERIMENT_SEEDS` (five seeds), aggregates every
metric into mean / standard deviation / per-seed values, and writes
`data/artifacts/experiment_metrics.json` plus seven publication-ready PNG
plots. All reported metrics come from the untouched test split. The
classifiers use their 0.5 probability threshold; the autoencoder's
reconstruction-error threshold is placed at the false-alarm budget on clean
validation windows, as is the fusion layer's. `--seeds`, `--output` and
`--no-plots` control the run.

`--dataset` chooses what the flights come from. `auto` (the default) uses real
ADS-B files when `data/raw/opensky` or `data/raw/mendeley` holds any and the
generated sample otherwise; `bootstrap` and `real` force one side. The export
records which it was, the SHA-256 of every imported file and what became of
its rows, so a reported number always states which bytes produced it.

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
rising pseudorange residuals, clock drift) and trains a spoofing classifier
with leave-one-scenario-out cross-validation. The simulated scenarios stand in
for TEXBAT and OAKBAT; extracted per-epoch features of those batteries are
imported by `ml_pipeline/datasets.py` and evaluated the same way, battery by
battery and across batteries. Features are centred on each scenario's own
median, because standing receiver offsets (clock bias, AGC) mean nothing
across scenarios and would otherwise decide unseen folds; the false-alarm
threshold is calibrated on clean scenarios held out of training.
`cross_source_consistency` compares ADS-B and GNSS positions message by
message and flags diverging pairs.

The numbers of the five-seed run on the bootstrap sample are in the
[Model Card](#model-card). In short: XGBoost is the strongest tabular detector
(ROC-AUC 0.83, recall 0.52 at a false-alarm rate below 0.001), fusion holds
that recall at a false-alarm rate of 0.010, the attack-family classifier names
ghost aircraft best (recall 0.40) and never names drift (0.00), and the LSTM
sequence classifier is the weakest detector by a wide margin. These are
results on synthetic data; they characterise the detectors, not real airspace.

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
| F1  | Data Ingestion            | `ml_pipeline/ingestion.py`, `ml_pipeline/datasets.py`          |
| F2  | Feature Pipeline          | `ml_pipeline/features.py`                                      |
| F3  | ML & Deep Models          | `ml_pipeline/models/baselines.py`, `models/sequence_model.py`  |
| F4  | Physics Layer             | `ml_pipeline/physics.py`                                       |
| F5  | GNSS & Cross-Source       | `ml_pipeline/gnss_module.py`                                   |
| F6  | Attack Simulator          | `ml_pipeline/attack_simulator.py`                              |
| F7  | Adversarial Lab           | `ml_pipeline/adversarial_lab.py`                                 |
| F8  | Fusion & Calibration      | `ml_pipeline/fusion.py`                                          |
| F9  | Explainability & UI       | `ml_pipeline/explainability.py`, `ui/`                           |
| F10 | Reproducible Export       | `scripts/run_experiments.py`, `ml_pipeline/datasets.py`        |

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
python -m backend.main                       # first run bootstraps the serving models (~15 s), then serves
python scripts/run_all.py serve -- --reload  # the same application, reloaded on every edit
```

One process serves the REST API, the WebSocket and the operator console:
open `http://127.0.0.1:8000/` for the console and `/docs` for the API
reference.

Both commands start the server with a single inference thread
(`OMP_NUM_THREADS=1`): one update infers one window, where the OpenMP thread
pools of PyTorch and XGBoost add scheduling jitter but no speed. On the
development laptop, under the load of about thirty other containers, the worst
of 99 replay updates went from 528 ms with the default pools to 172 ms, and
the first-start bootstrap from 19.7 s to 14.3 s (one run each). Training and
experiments are not affected: they keep every core.

The inference service loads the XGBoost detector, the hardened LSTM, the
physics engine, the fusion calibrator and a SHAP explainer once at startup;
a full single-track update (features, physics, ML, fusion) measures tens of
milliseconds, far inside the one-second budget. Live software attacks can be
armed at `replay/start` or injected on demand: `ghost`, `drift`, `replay`,
`icao_spoofing` and `pgd` (which perturbs the *reported* velocity, track and
vertical rate in the PGD direction while the position stays true — the
evasion attempt itself creates the mismatch a defender can see).

## Operator console

The primary operator console is a dark-tactical **React + TypeScript** ATC &
Aviation SOC workstation in `frontend/` (served via Vite in dev on `:5173` or
Nginx in Docker on `:3000`, proxying `/api/` and `/ws/` to FastAPI on `:8000`).
A legacy NiceGUI console also remains mounted on FastAPI (`ui/`) for `test_07`.

| View | What it shows |
| ---- | ------------- |
| **1. Airspace Radar** | Full-viewport dark Leaflet map (`Esri World Dark Gray Canvas`, key-free) with toggleable Range Rings & Azimuth Grid, smooth in-place rotated SVG aircraft markers (`<35` emerald, `35–69` amber, `>=70` crimson), fading trails, toggleable ATC data blocks (`ICAO24 · FLxxx · xxxKT`), provenance badges, floating Replay Controls (`Start / Pause / Resume / Stop / 1x–10x`), collapsible Demo Attack Injector (`Ghost`, `Drift`, `Replay`, `ICAO Spoofing`, `PGD`), and Live Threat Feed. |
| **Track & SHAP Inspector** | Click any aircraft marker or alert: non-modal slide-over drawer with a camera **Follow** lock toggle, circular Risk Gauge (0–100), Fusion Evidence breakdown (ML vs Physics vs Cross-Source), glowing Physics Rule Violations, `recharts` telemetry & risk timeline, and Top-5 SHAP Feature Attribution bars. |
| **2. Threat & Alert Log** | Searchable, filterable SOC triage table of persisted `/api/v1/alerts` with severity/family/provenance filters, one-click SHAP inspection, and CSV export. |
| **3. Robustness Lab (E1–E9)** | Recharts visualizations covering E1–E9 & RQ1–RQ5 from `data/artifacts/experiment_metrics.json`; run `python -m scripts.run_experiments` first if the view prompts to generate metrics. |

A five-minute demo: press **Start**; click a marker to open the inspector;
pick a target and fire **Position Drift** (Short) in the injector and watch the
aircraft turn red, the alert appear in the feed and the SHAP drivers fill in;
pause, resume, change the speed, reset; finish in the Robustness Lab.

How it stays smooth: the replay engine hands every event to each open console
tab in-process. A listener only folds the event into that tab's state and
raises a flag; a timer repaints at most eight times a second, and each painter
updates existing elements (a marker moves, a trail appends a point, a label
changes text, an alert row is re-ranked) instead of rebuilding the page. Tab
switches never lose the map or the charts, and an alert row stays the same
element from the moment it appears, so a click on it lands even while alerts
stream in.

To verify all of it in a real Chromium — start, inspect, inject until an alert
is raised, pause, reset, lab charts, CSV download, and zero page, console or
request errors — run, with the server up:

```bash
python -m pip install -r requirements-verify.txt && python -m playwright install chromium   # once
python scripts/verify_console.py --url http://127.0.0.1:8000/ --screenshots data/artifacts/screenshots
```

It runs against whichever server answers `--url`, the container's included.
`requirements-verify.txt` is `requirements.txt` plus Playwright; the pytest
suite and the container image do not need it.

## Test suite

`tests/` is a seven-layer pytest suite. Each layer maps onto the PRD's
requirements, and nothing in it writes into `data/`:

| Layer | File                                | Verifies                                                                    |
| ----- | ----------------------------------- | --------------------------------------------------------------------------- |
| 1     | `test_01_data_and_splits.py`        | F1, the data contract and its guardrails: the generator's Parquet files, ingestion and deduplication, real-data import, and zero aircraft overlap across train, validation and test under every split strategy |
| 2     | `test_02_features_and_physics.py`   | F2 and F4: finite window features, a scaler fitted on the training split only, kinematic limits that clean flight keeps and impossible motion breaks |
| 3     | `test_03_models_and_attacks.py`     | F6, F3 and F5: the four attack families and their tags, every detector's training, checkpoints and score ranges, GNSS leave-one-scenario-out and cross-source consistency |
| 4     | `test_04_adversarial_fusion_shap.py`| F7, F8 and F9's explanations: FGSM, PGD and temporal attacks inside their budgets, poisoning at 1, 5 and 10 %, sanitization, adversarial training, the calibrated 0-100 risk, SHAP drivers |
| 5     | `test_05_experiments_e1_to_e9.py`   | F10 and RQ1-RQ5: two fast harness runs and their export, and the E8 latency gate |
| 6     | `test_06_backend_api_ws.py`         | every REST route, the WebSocket stream, persistence, the 404 and 422 handling and the status header on every response |
| 7     | `test_07_nicegui_ui.py`             | F9: the console's state and painters in-process, then the mounted page under NiceGUI's simulated user (the disclaimer on every tab, the three tabs, the replay controls, the Live Demo Attack Injector) |

`tests/test_08_deployment.py` adds the contract of the helper script, the
container files and the entry point.

```bash
python -m pytest                                        # everything, about six minutes
python -m pytest tests/test_03_models_and_attacks.py -k gnss
```

`tests/conftest.py` builds one small world per session (a 15-flight sample,
the detectors trained on it, a serving set, two fast experiment exports) and
gives every test the same seeds and its own SQLite store. The data directory
is redirected to a temporary folder before `ml_pipeline.config` is imported,
and the session fails if anything was written into the repository's `data/`.
The simulated-user tests start the real application object,
`backend.main.app`, for the duration of each test.

## Quickstart

Two roads to the same screen. You need either a 64-bit Python 3.11, 3.12 or
3.13 interpreter, or Docker with the Compose plugin, and nothing else.

### With a local Python + React environment

1. **Terminal 1 — FastAPI backend (`http://127.0.0.1:8000`):**

```bash
python -m venv .venv
.venv\Scripts\activate               # Windows
source .venv/bin/activate            # macOS or Linux

python -m pip install -r requirements.txt
python scripts/run_all.py bootstrap  # sample data -> dataset -> splits -> features -> serving models
uvicorn backend.main:app --reload    # or: python scripts/run_all.py serve
```

2. **Terminal 2 — React ATC Console (`http://127.0.0.1:5173`):**

```bash
cd frontend
npm install                          # once
npm run dev
```

Open <http://127.0.0.1:5173/> in your browser (Vite automatically proxies `/api` and `/ws` to `http://127.0.0.1:8000`).

`scripts/run_all.py` is the one entry point for the whole project. Every
command runs real pipeline modules with the current interpreter and stops at
the first failure, passing its exit code on:

| Command                                   | What it does                                                                                                      |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `python scripts/run_all.py bootstrap`     | Generates the sample, ingests it and writes the splits, the window features and the serving models. About a minute; needs no external dataset. |
| `python scripts/run_all.py serve`         | Serves the API and the console until Ctrl+C. `serve -- --reload` reloads on every edit.                           |
| `python scripts/run_all.py test`          | The whole pytest suite, about six minutes. Whatever follows the command goes to pytest: `test -k gnss -q`. |
| `python scripts/run_all.py experiments`   | E1-E9 over the five seeds, an hour or more, exported under `data/artifacts/`. Options go to the harness: `experiments --seeds 42`. |
| `python scripts/run_all.py all`           | bootstrap, experiments, test, then serve.                                                                         |

`bootstrap` leaves this behind:

| Output                                             | Contents                                                               |
| -------------------------------------------------- | ---------------------------------------------------------------------- |
| `data/raw/sample/adsb_tracks.parquet`              | About 159,000 rows: 150 flights, 5 regions, 6 days                    |
| `data/raw/sample/gnss_features.parquet`            | One tracking record per message                                        |
| `data/raw/sample/generator_manifest.json`          | Seed, settings, counts and file hashes                                 |
| `data/processed/adsb_clean.parquet`                | Canonical schema, deduplicated, every row tagged                       |
| `data/processed/splits/<strategy>/`                | `train`, `val`, `test` Parquet and a `manifest.json`                   |
| `data/processed/features/flight/`                  | Window tables and sequence tensors                                     |
| `data/models/feature_scaler_flight.joblib`         | Fitted on the training split only                                      |
| `data/models/serving/`                             | The served detectors, the fusion layer and a `manifest.json` with their held-out figures |

Each step is also a module with a `--help` of its own (`python -m
ml_pipeline.ingestion --help`, `python -m ml_pipeline.splits --help`, `python -m
ml_pipeline.features --help`); `bootstrap` runs exactly these in order. The
generator's `--flights-per-cell`, `--days` and `--regions` options scale the
sample up or down.

`pytest.ini` puts the repository root on the import path, so the suite runs
without installing the packages. Scripts and pipeline stages are run as
`python -m <module>` from the repository root for the same reason.

Python 3.11 is the oldest supported version. The newest releases of NumPy,
SciPy, XGBoost and SHAP require 3.12 or later, so those four are pinned to
their last releases that still support 3.11. Python 3.12 or 3.13 is the better
choice for day-to-day work.

### With Docker Compose

```bash
docker compose up --build
```

The first build installs pinned Python and Node dependencies at build time and
packages both services:
- **React ATC & Aviation SOC Console (Nginx):** <http://127.0.0.1:3000/> (proxies `/api/` and `/ws/` with WebSocket Upgrade headers to `backend:8000`)
- **FastAPI Backend & API Docs:** <http://127.0.0.1:8000/docs> and <http://127.0.0.1:8000/api/v1/health>

- **Offline at run time.** Everything both containers need is installed at build
  time, so a started stack downloads nothing. The only outward request the
  console makes is for Esri World Dark Gray Canvas basemap tiles; without network access
  the map falls back to its dark radar grid & range rings and everything else works.
- **`./data` is a bind mount** at `/app/data`: what the host pipeline wrote is
  what the container serves, and files dropped into `data/raw/` appear inside.
  With no serving models there, the first start trains them (about 15 s); the
  health check's start period allows for it.
- **The alert store survives.** The SQLite database lives on the named volume
  `skyshield-state`, so alerts, track points and replay history are kept
  across `docker compose down` and image rebuilds.
- **Locked down.** The `backend` container runs as an unprivileged user (uid 10001) on a
  read-only root filesystem with every Linux capability dropped, and `frontend`
  waits until `backend`'s `/api/v1/health` check reports healthy.

```bash
docker compose logs -f backend frontend                                  # follow logs
docker compose down                                                      # stop; ./data and the volume are kept
docker compose run --rm backend python scripts/run_all.py test           # the suite, inside the image
docker compose run --rm backend python scripts/run_all.py bootstrap      # bootstrap into ./data, inside the image
docker compose run --rm backend python scripts/run_all.py experiments    # experiments, inside the image
docker compose run --rm backend python -m ml_pipeline.datasets           # survey data/raw, inside the image
```

`python scripts/run_all.py --docker <command>` runs the same through the
helper: `--docker serve` is `docker compose up --build`, `--docker build` and
`--docker down` are the compose commands of that name, and `--docker
bootstrap`, `experiments` and `test` start the one-off containers above.

Variables, from the shell or from a `.env` file next to `docker-compose.yml`:

| Variable                   | Default     | Purpose                                                                                              |
| -------------------------- | ----------- | ---------------------------------------------------------------------------------------------------- |
| `SKYSHIELD_BIND`           | `127.0.0.1` | Host interface to publish backend port 8000 on.                                                      |
| `SKYSHIELD_PORT`           | `8000`      | Host port for the FastAPI backend; container port stays 8000.                                        |
| `SKYSHIELD_FRONTEND_BIND`  | `127.0.0.1` | Host interface to publish React/Nginx port 3000 on.                                                  |
| `SKYSHIELD_FRONTEND_PORT`  | `3000`      | Host port for the React ATC Console; Nginx container port stays 80.                                  |
| `SKYSHIELD_LOG_LEVEL`      | `INFO`      | `DEBUG`, `INFO`, `WARNING` or `ERROR`.                                                               |

Port 8000 taken? `SKYSHIELD_PORT=8001 docker compose up --build`
(PowerShell: `$env:SKYSHIELD_PORT = 8001` first).

The suite needs no Docker: it reads the container files but never runs them.
`docker compose config --quiet` stays a manual check.

## Running real data

SkyShield fetches nothing itself. Each source has its own access procedure,
so you download the files and drop them into `data/raw/`. Four folders, one
per source; the folder decides how a file is read, so keep the names:

```
data/raw/
├── sample/      the generated bootstrap sample (not real; leave it alone)
├── opensky/     state vectors exported from OpenSky's historical database
├── mendeley/    the ADS-B Message Injection Attacks Dataset
├── texbat/      per-epoch tracking features you extracted from TEXBAT recordings
└── oakbat/      the same for OAKBAT
```

Files may be CSV, JSON (OpenSky's `states` document) or Parquet (`.parquet`,
`.pq`), in subfolders if you like. Files named `README*`, `LICENSE*`,
`CITATION*` and hidden files are ignored, so a dataset's own notes can stay
next to it; every other file is hashed (SHA-256) and imported. Nothing here
decodes radio signals: raw IQ recordings are never read, only tracking
features (PRD 6.1).

### 1. OpenSky: recorded flights

OpenSky's historical database is queried through Trino after a one-time access
request: register at <https://opensky-network.org>, verify the address, then
*My OpenSky → Request Data Access* ([official guide](https://openskynetwork.github.io/opensky-api/trino.html)).
With the [Trino CLI](https://trino.io/docs/current/client/cli.html) installed,
export one hour of state vectors as CSV (use your lowercase OpenSky user
name; a browser window opens for the login). `CSV_HEADER` writes the column
names as the first line, which ingestion needs:

```bash
trino --user="$USER" --password --server=https://trino.opensky-network.org \
      --external-authentication --catalog minio --schema osky \
      --output-format=CSV_HEADER \
      --execute "SELECT time, icao24, lat, lon, velocity, heading, vertrate, callsign,
                        onground, spi, squawk, baroaltitude, geoaltitude
                 FROM state_vectors_data4
                 WHERE hour = 1717243200
                   AND time - lastcontact <= 15
                   AND lat IS NOT NULL AND lon IS NOT NULL" \
      > data/raw/opensky/2024-06-01T12.csv
```

`hour = 1717243200` is the start of 2024-06-01 12:00 UTC: the Unix timestamp
of the hour, OpenSky's partition column, which every query must filter on.
`time - lastcontact <= 15` drops stale vectors, as OpenSky recommends. Keep to
the database's rules: query hour by hour, at most two queries at once, none
longer than 30 minutes. Export several hours over at least three UTC days and
across at least three regions if you want E6's held-out splits to run. Units
are OpenSky's (metres, metres per second, Unix seconds), which is what the
data contract expects; `time` has one-second resolution, so messages of one
aircraft inside the same second collapse into one row.

### 2. Mendeley: recorded flights with the authors' attacks

The *ADS-B Message Injection Attacks Dataset* (Hadjar Ould Slimane, Mendeley
Data 2022, [doi:10.17632/6fhw732ccz.1](https://doi.org/10.17632/6fhw732ccz.1),
CC BY 4.0) holds 22,316 messages: authentic OpenSky samples labelled 0 and
injected ones labelled 1 (path modification), 2 (ghost aircraft injection)
and 3 (velocity drift); the fields are listed in Slimane et al. (2022)
([NSF PAR](https://par.nsf.gov/servlets/purl/10354439)). Unpack the download
into `data/raw/mendeley/` and keep the `Label` column.

SkyShield reads the file through its label column and reports what became of
every row:

- **Label 0** messages are recorded flights: tagged `real_recorded`, they are
  the victims the attack simulator works on.
- **Labels 1 and 2** are injected rows, tagged `simulated_attack` whatever the
  file says, and filed as `drift` and `ghost`. An injected row that carries the
  same aircraft identity and timestamp as a recorded message takes its place,
  so no injected message is lost to deduplication; the count is reported as
  `replaced_recorded_rows`.
- **Label 3** (velocity drift) has no SkyShield family — the four families
  differ in *what* is falsified, not how — so those rows are left out and
  counted. To treat them as position drifts instead, say so:
  `--label-map 3=drift`. The mapping in force is recorded in the export.
- `RSS` and `Doppler Shift` are not used by any detector; they are ignored.

SkyShield assumes OpenSky's units for every file (metres, metres per second,
vertical rate in metres per second). The dataset's legitimate messages are
OpenSky samples, so this should hold; confirm it in the readme inside the
download before trusting the physics limits.

### 3. TEXBAT and OAKBAT: GNSS tracking features

TEXBAT (UT Austin Radionavigation Lab, raw GPS L1 recordings of clean and
spoofed scenarios) and OAKBAT (Oak Ridge National Laboratory; Albright et
al., ION GNSS+ 2020; [OSTI record](https://www.osti.gov/biblio/1664429) and
the `oakbat` GitHub organisation) are sets of receiver recordings. SkyShield
does not decode them: extract per-epoch tracking features with a software
receiver of your choice and write one table per battery (or per scenario)
into `data/raw/texbat/` or `data/raw/oakbat/`. This extraction is a manual
step outside this repository.

A table is valid when it has:

| Column (accepted spellings)                                             | Meaning                                          |
| ----------------------------------------------------------------------- | ------------------------------------------------ |
| `scenario` (`scenario`, `scenario_name`, `data_set`, `recording`, ...)   | Scenario name; without it, the file's name is used |
| `timestamp` (`timestamp`, `time`, `epoch`, `rx_time`, `tow_s`)           | Epoch time: Unix seconds; milliseconds to nanoseconds are recognised by magnitude. A receiver time of week in seconds is accepted too, as the classifier needs only the order and spacing of epochs within a scenario. |
| `satellite_count` (`num_sats`, `n_sats`, `sv_count`, ...)                | Satellites tracked                                |
| `cn0_db_hz_mean`, `cn0_db_hz_min` (`cn0_mean`, `cno_min`, ...)           | Carrier-to-noise of the tracked satellites, dB-Hz |
| `pseudorange_residual_m`                                                | Pseudorange residual, metres                      |
| `clock_bias_m`, `clock_drift_mps`                                       | Receiver clock bias and drift                    |
| `position_innovation_m`, `velocity_innovation_mps`                       | Kalman-filter innovations                        |
| `agc_units` (`agc`, `gain`)                                             | Automatic gain control                           |
| `is_spoofed` (`spoofed`, `label`, `is_attack`)                           | 1 for a spoofed epoch, 0 for a clean one (`true`/`false`, `spoofed`/`clean` also parse) |

Rows are tagged `real_recorded`, spoofed epochs carry the attack family
`gnss_spoofing`. A battery must contain both clean and spoofed scenarios and
at least one scenario with clean *and* spoofed epochs; otherwise the import
stops with a `ValueError`, because the detector is trained on clean scenarios
and evaluated on unseen ones. The classifier is then trained and evaluated
per battery with leave-one-scenario-out cross-validation and across
batteries (train on one, test on the other).

Honest status: the table above is SkyShield's own contract, so your
extraction has to produce these columns. The importer is tested on stand-in
tables that follow it; no real TEXBAT or OAKBAT recording was available on
the development machine (the TEXBAT site did not answer), so it has not yet
run on the real files. Check the import report before citing a number.

### 4. Check, then run

```bash
python -m ml_pipeline.datasets                        # what was found, what became of it, can it be used
python -m ml_pipeline.datasets --label-map 3=drift    # the same, with the mapping you intend to run with
python -m ml_pipeline.datasets --json > data/artifacts/real_data_survey.json

python scripts/run_all.py experiments                 # auto: real ADS-B files as soon as there are any
python -m scripts.run_experiments --dataset real --label-map 3=drift \
       --min-track-messages 120 --attack-messages 60  # short real tracks need smaller attacks
```

The survey hashes every file, splits each one into recorded and injected rows,
and counts aircraft with a long enough gap-free run. Its verdict comes from
the harness's own rule, so a capture it calls usable will start, and one it
refuses names every reason. Real tracks are shorter and gappier than the
generated ones: when the simulator refuses, lower `--min-track-messages`
together with `--attack-messages`, or `--attacks-per-family`, or export more
hours. Holding out whole regions or days (E6) needs at least three of each;
with fewer, those two strategies are skipped and the export says so.

In the export, the top-level `dataset` block records which files were read
(with hashes), what became of their rows, the label mapping and any skipped
strategy. Compare the real-data numbers with the bootstrap numbers of the
[Model Card](#model-card): the gap between them is the honest measure of how
far synthetic results transfer.

## Model Card

**Model.** SkyShield's served set, built by `InferenceService.bootstrap` and
loaded once per process:

| Component          | What it is                                                                                   | Fitted on                                              |
| ------------------ | -------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| XGBoost detector   | Gradient-boosted trees over the 56 window features; gives the ML anomaly score               | training windows, clean and attacked                   |
| Hardened LSTM      | Sequence classifier over 30-message windows; names the family of an alert; PGD adversarial training, ε = 0.1 | training windows plus adversarial examples regenerated every epoch |
| Physics rules      | Kinematic feasibility limits per aircraft class; no learned weight                            | nothing: cited limits                                  |
| Fusion             | Logistic regression over the three evidence streams, isotonic-calibrated; threshold at the 1 % false-alarm budget | training and clean validation windows   |
| SHAP               | TreeExplainer attributions of the XGBoost detector                                           | —                                                      |

|             |                                                                                                                                    |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Version     | Project `0.1.0`. Served set: `data/models/serving/manifest.json`. Experiment export: `data/artifacts/experiment_metrics.json`, generated 2026-11-27 from seeds 42, 7, 123, 2024 and 31415. |
| Intended use | Academic evaluation of the adversarial robustness of ADS-B and GNSS attack detectors, and the operator-console demonstration.         |
| Out of scope | Anything operational. Not a certified aviation safety system; it drives no radio and no live network.                               |
| Training data | The generated bootstrap sample only (see the [Data Card](#data-card)). No real capture contributed to any number below.             |
| Metrics     | Test split only, mean ± standard deviation over the seeds, every detector on the same windows.                                        |

**Detection (E1, binary).**

| Detector              | Precision    | Recall       | False-alarm rate | ROC-AUC       | PR-AUC        |
| --------------------- | ------------ | ------------ | ---------------- | ------------- | ------------- |
| Random Forest         | 0.73 ± 0.39  | 0.51 ± 0.33  | 0.004 ± 0.008    | 0.87 ± 0.08   | 0.74 ± 0.15   |
| **XGBoost (served)**  | 0.80 ± 0.40  | 0.52 ± 0.33  | 0.000 ± 0.000    | 0.83 ± 0.10   | 0.70 ± 0.18   |
| LSTM classifier       | 0.02 ± 0.02  | 0.26 ± 0.34  | 0.611 ± 0.155    | 0.38 ± 0.16   | 0.05 ± 0.02   |
| LSTM autoencoder      | 0.23 ± 0.14  | 0.10 ± 0.09  | 0.011 ± 0.006    | 0.61 ± 0.08   | 0.19 ± 0.07   |

A test split holds about 48 attacked windows, so single-seed numbers are
coarse. On the four seeds whose test split holds attacked windows, XGBoost's
recall is 0.63, 0.58, 0.37 and 1.00; seed 123's holds none, which counts as 0
and explains the wide spread.

**Attack family (E2, per-class recall of the five-class classifiers).**

| Truth            | Random Forest | XGBoost | LSTM classifier |
| ---------------- | ------------- | ------- | --------------- |
| clean            | 1.00          | 1.00    | 0.41            |
| ghost            | 0.29          | 0.40    | 0.00            |
| drift            | 0.00          | 0.00    | 0.00            |
| replay           | 0.00          | 0.01    | 0.08            |
| icao_spoofing    | 0.25          | 0.17    | 0.13            |
| macro            | 0.48          | 0.48    | 0.10            |

A drift is built to stay kinematically plausible, so to a sequence model its
windows look clean. In the console it is the physics rules that surface a
position drift, and the fusion layer that raises the alert.

**Fusion ablation (E4, XGBoost detector).**

| Evidence fused               | Detection recall | False-alarm rate |
| ---------------------------- | ---------------- | ---------------- |
| ML anomaly score alone       | 0.519            | 0.024            |
| All three streams, no physics | 0.537            | 0.012            |
| All three streams             | 0.522            | 0.010            |

Mean fusion weights: ML anomaly 9.38, physics 0.55, cross-source −0.75. The
physics stream buys the false-alarm budget, not recall.

**Adaptive adversary (E3, the LSTM sequence classifier; clean recall 0.31).**

| Evasion attack                   | ε = 0.01         | ε = 0.05         | ε = 0.1          | ε = 0.3          |
| -------------------------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| FGSM: recall / attack success    | 0.28 / 0.21      | 0.21 / 0.23      | 0.21 / 0.25      | 0.20 / 0.31      |
| PGD: recall / attack success     | 0.27 / 0.21      | 0.18 / 0.35      | 0.13 / 0.48      | 0.10 / 0.55      |

Message shift: recall 0.35, attack success 0.14. Time warp: 0.31 and 0.05.

**Hardening (E5, four seeds; seed 123 was skipped).**

| Model                    | Robust accuracy under PGD | Clean accuracy | Training time |
| ------------------------ | ------------------------- | -------------- | ------------- |
| Standard training        | 0.13                      | 0.42           | 12.8 s        |
| PGD adversarial training | 0.33                      | 0.28           | 18.4 s        |

**Generalisation (E6, XGBoost detector).**

| Split                        | F1    | PR-AUC | Recall | F1 drop |
| ---------------------------- | ----- | ------ | ------ | ------- |
| In-domain (held-out flights) | 0.90  | 0.70   | 0.52   | —       |
| Unseen regions               | 0.64  | 0.56   | 0.18   | 0.26    |
| Unseen days                  | 0.74  | 0.49   | 0.35   | 0.17    |

**Poisoning and sanitization (E7, XGBoost detector; attacked training labels flipped to clean).**

| Nominal rate | Achieved      | Recall without sanitization | Recall with sanitization | Clean baseline |
| ------------ | ------------- | --------------------------- | ------------------------ | -------------- |
| 1 %          | 1.0 %         | 0.340                       | 0.477                    | 0.516          |
| 5 %          | 4.5 %         | 0.000                       | 0.000                    | 0.516          |
| 10 %         | 4.7 %         | 0.000                       | 0.000                    | 0.516          |

Only about 180 attacked training labels exist to flip, which caps the nominal
5 % and 10 % settings at 4.5 % and 4.7 %. At that point detection collapses
with or without sanitization; sanitization, which removes about 3 % of the
clean training rows as outliers, recovers most of the loss at 1 %.

**Latency (E8).** 116.6 ± 22.6 ms per track update, p95 140.4 ms, p99
151.7 ms, 8.9 track updates per second, 737 MB peak RAM, 77.5 % CPU, against
a 1000 ms budget; 40 updates per seed. Measured in the harness process with
the libraries' default thread pools, on the development laptop; the server
runs single-threaded (see [Serving](#serving-the-backend-and-the-console)).

**Explanations (E9).** The top SHAP drivers agree with the mechanism of the
injected attack in 1.00 ± 0.00 of the explained alerts (36.4 windows per
seed).

**GNSS spoofing (leave-one-scenario-out, simulated scenarios).** ROC-AUC
0.997 to 0.999 and recall 0.995 to 0.997 across the seeds, at a false-alarm
rate of 0.025 to 0.076 over the nine evaluable folds of thirty: above the
1 % budget in every seed.

**The served set** (`data/models/serving/manifest.json`; seed 42, six
classifier epochs): held-out detection precision 1.00, recall 0.625,
false-alarm rate 0.00, ROC-AUC 0.81; fusion threshold 0.44; weights ML
anomaly 9.18, physics 0.63, cross-source 0.22.

**Limitations.**

- Every number comes from synthetic flights and software attacks. The
  real-data path exists and is tested on stand-ins, but no real capture has
  been evaluated yet; until one is, these figures characterise the detectors
  on this generator, not on real airspace.
- The detectors miss about half of the attacked windows, and the family label
  on an alert comes from the weakest model: treat it as a hint. The SHAP
  drivers and the physics rule cards in the inspector are the better
  explanation of an alert.
- A hardened LSTM still lets an adaptive PGD attacker through two times in
  three, at the cost of a third of its clean accuracy.
- Training labels poisoned at five percent or more defeat the detector with
  or without sanitization.
- The GNSS false-alarm rate is above its budget in every seed, and the GNSS
  scenarios are simulated stand-ins for TEXBAT and OAKBAT.
- During replay the cross-source stream is zero (no GNSS feed), and with real
  ADS-B files its reference comes from a simulated receiver
  (`datasets.gnss_reference`).
- Test splits are small (about 48 attacked windows), so per-seed spread is
  wide; read the means together with the standard deviations.

## Data Card

See also [docs/cards/data_card.md](docs/cards/data_card.md) (including the GNSS / TEXBAT / OAKBAT stand-in validation statement) and [docs/cards/model_card.md](docs/cards/model_card.md).

SkyShield has two kinds of data: the generated bootstrap sample, which every
reported number is built on, and the real-data import path, whose importer is
tested on stand-in tables: OpenSky's and Mendeley's published layouts, and
SkyShield's own table contract for TEXBAT and OAKBAT.

### Bootstrap sample

|                 |                                                                                                                                      |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Purpose         | Train and evaluate every detector when no real capture is at hand; feed the console demo.                                             |
| Source          | Generated by `scripts/generate_sample_data.py` from flight-profile models. No real aircraft, route, callsign or identity.             |
| Size            | About 159,000 ADS-B rows: 150 flights over 5 regions and 6 days, and one GNSS tracking record per message.                            |
| Harness sample  | Per seed: 30 flights, 174 to 2,399 messages each (about 31,500 messages), plus 1,440 injected attack rows, 360 per family; 33 aircraft identities; 4,484 / 921 / 896 train / validation / test windows. |
| Composition     | Airliners crossing five named regions (London TMA, Frankfurt, New York, Dubai, Singapore) with cruise, climb, descent and coordinated turns; sensor noise, broadcast quantisation, missing fields, duplicated messages and a few corrupt rows. |
| Attacks         | Ghost, drift, replay and ICAO spoofing, injected in software by `ml_pipeline/attack_simulator.py`, three per family per seed.        |
| Provenance      | Every row tagged `simulated_clean`; attack rows `simulated_attack`, with `attack_type` and `label`. The tag is never inferred from a file or folder name. |
| Collection      | Deterministic: the same seed gives byte-identical files. `generator_manifest.json` records the seed, settings, counts and file hashes. |
| Splits          | Whole aircraft (`icao24`), 70 / 15 / 15 %, never shuffled across splits; `cross_region` and `cross_time` hold out whole regions and days; GNSS uses leave-one-scenario-out. Every split is asserted disjoint before it is written. |
| Preprocessing   | Validated and deduplicated by `ml_pipeline/ingestion.py`; 56 window features over 30-message windows, starting every 5 messages; a median imputer and standard scaler fitted on the training split only. |
| Known limitations | Synthetic motion is smoother than real traffic: few coverage gaps, no weather, no mode-S outliers and no receiver artefacts beyond those simulated. GNSS features are stand-ins, not recordings. |
| Retention       | Never committed; regenerate with `python scripts/run_all.py bootstrap`.                                                                               |

### Real data

| Source     | What it is                                                            | Where it goes            | Licence and citation                                                        |
| ---------- | --------------------------------------------------------------------- | ------------------------ | --------------------------------------------------------------------------- |
| OpenSky    | Recorded state vectors from the historical database (Trino)           | `data/raw/opensky/`      | OpenSky Network terms for research accounts; cite Schäfer et al., *Bringing up OpenSky*, IPIN 2014. |
| Mendeley   | OpenSky samples plus the authors' injected attacks, 22,316 messages   | `data/raw/mendeley/`     | CC BY 4.0; cite Hadjar Ould Slimane, Mendeley Data, 2022, doi:10.17632/6fhw732ccz.1. |
| TEXBAT     | Raw GPS L1 recordings, clean and spoofed (UT Austin)                   | `data/raw/texbat/`       | As the Radionavigation Lab's page states; cite the dataset and its paper.   |
| OAKBAT     | Raw GPS recordings, clean and spoofed (Oak Ridge)                      | `data/raw/oakbat/`       | As the distribution states; cite Albright et al., ION GNSS+ 2020.            |

- **Provenance.** Recorded rows are tagged `real_recorded`; rows a dataset's
  authors injected are tagged `simulated_attack`. Every file is hashed and the
  export records the hash, the row counts and the label mapping in force.
- **Preprocessing.** The same ingestion and validation as the sample; real
  ADS-B comes without GNSS, so the cross-source reference is a simulated
  receiver following each recorded flight (`datasets.gnss_reference`), tagged
  `simulated_clean`.
- **Known limitations.** Real tracks are shorter and gappier than simulated
  ones, which lowers the share of aircraft the attack simulator can use; the
  survey (`python -m ml_pipeline.datasets`) says how many. The importers have
  not yet run on the real files; see [Running real data](#running-real-data).
- **Retention.** Never committed. `data/raw/` is in `.gitignore` and in
  `.dockerignore`.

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
| 6     | Docker packaging, end-to-end verification, academic documentation   | Container stack, Model Card and Data Card | Done    |
