<!-- Banner: add docs/banner.png here -->

<h1 align="center">SentryMesh</h1>

<p align="center">A two-tier IoT intrusion-detection demo: a cloud tier trains and selects among six classifiers, and a fog/edge tier serves only the winner against a live simulated gateway stream.</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" />
  <img alt="Flask" src="https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white" />
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-2.0-EB5B2A?logo=xgboost&logoColor=white" />
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.4-F7931E?logo=scikitlearn&logoColor=white" />
</p>

## What is SentryMesh?

Edge intrusion detection has a cost problem: the strongest model is rarely the one a gateway can run per packet. SentryMesh makes that trade-off explicit — it trains six candidate classifiers under one evaluation harness, applies a documented accuracy-versus-lightness rule to pick a single deployment winner, then replays a drifted traffic stream through only that winner while reporting live accuracy, per-class breakdown and per-record latency. A DBSCAN backstop flags traffic that looks like nothing in the training regime, standing in for zero-day traffic.

Built as the CSC701 Machine Learning elective mini-project (University of Mumbai, Rev-2019 'C' Scheme, Semester VII).

## Screenshots

| Overview — idle | Overview — live stream running |
| --- | --- |
| ![Overview idle](docs/screenshots/01-dashboard.png) | ![Overview live](docs/screenshots/02-overview-live.png) |

| Live detection feed | Model lab |
| --- | --- |
| ![Live detection](docs/screenshots/03-live-detection.png) | ![Model lab](docs/screenshots/04-model-lab.png) |

![Investigate a device](docs/screenshots/05-investigate-device.png)

## Features

### Implemented

| Area | What it does | Where |
| --- | --- | --- |
| Cloud training sweep | Trains Logistic Regression, CART, Random Forest, XGBoost, RBF SVM and a soft-voting ensemble (LR+DT+XGB) with an identical evaluation harness | `sentrymesh/cloud.py`, `POST /api/train` |
| Deployment selection | Applies an explicit accuracy-vs-lightness rule and exports the winner as a joblib artifact | `select_winner()`, `export_deployment()` |
| Fog/edge serving | Loads only the deployed winner and classifies the stream record by record | `sentrymesh/edge.py` |
| Live simulator | Deterministic stream with speed control (1×/20, 5×/100, 20×/400 records per second), pause/reset | `POST /api/sim/*` |
| Live accuracy | True labels carried through the drifted stream, so the edge tier reports accuracy on unseen data | `/api/state`, `/api/timeseries` |
| Anomaly backstop | DBSCAN over the feature space flags an `ANOMALOUS` class outside the four supervised classes | `sentrymesh/edge.py` |
| Per-device forensics | Device list and per-device drill-down with its classified traffic | `/api/devices`, `/api/device/<ip>` |
| Dataset flexibility | Uses a local TON_IoT `train_test_network.csv` (or a CICIoT2023 partition) if present, otherwise a seeded synthetic IoT-flow generator with a realistic class imbalance | `sentrymesh/datasets.py` |
| UI | Single-page dark/light dashboard with Overview, Model Lab, Live Detection, Investigate Device and How It Works | `static/` |

### Status / Roadmap

- **Metrics are from a synthetic/committed training run.** `artifacts/training_result.json` records XGBoost as the winner with accuracy 0.9921, macro-F1 0.9706, 5-fold CV macro-F1 0.9735 ± 0.0031, 423.7 KB model and 0.0078 ms/record. These come from the harness in this repo, not from a field deployment.
- **The generator is not real traffic.** Without a downloaded dataset file the simulator is deterministic synthetic data, so live accuracy shows the pipeline working end to end rather than real-world detection quality.
- Everything runs in one Flask process; there is no container setup or model server in the repository.

## Architecture

```
SentryMesh/
├─ run.py                      # entry point: python run.py
├─ train.py                    # CLI training sweep
├─ sentrymesh/
│  ├─ app.py                   # Flask app + REST API
│  ├─ cloud.py                 # candidates, selection rule, export
│  ├─ edge.py                  # deployed-winner inference + DBSCAN backstop
│  └─ datasets.py              # TON_IoT / CICIoT2023 loaders, synthetic generator
├─ static/                     # index.html, app.js, style.css
├─ artifacts/                  # deployed_model.joblib, training_result.json
├─ paper/                      # LaTeX write-up and figures
└─ docs/screenshots/
```

```mermaid
flowchart LR
    D[TON_IoT / CICIoT2023 CSV<br/>or synthetic generator] --> CLOUD[Cloud tier: train 6 candidates]
    CLOUD --> SEL{Accuracy vs lightness rule}
    SEL --> WIN[Deployed winner: XGBoost]
    WIN --> EDGE[Fog/edge tier: per-record inference]
    SIM[Live simulator] --> EDGE
    EDGE --> DB[DBSCAN anomaly backstop]
    EDGE --> API[Flask API]
    DB --> API
    API --> UI[Overview / Live Detection / Device view]
```

## Tech stack

| Layer | Choice |
| --- | --- |
| Models | scikit-learn 1.4 (LogisticRegression, DecisionTree, RandomForest, SVM), XGBoost 2.0, VotingClassifier |
| Anomaly detection | DBSCAN (scikit-learn) |
| Data | pandas 2.0, NumPy 1.26 |
| Serving | Flask 3.0, joblib artifacts |
| UI | Vanilla HTML/CSS/JS |
| Tooling | Flask dev server, joblib artifacts, LaTeX paper sources |

## Setup

### Prerequisites

- Python 3.11
- pip

### Install and run

```bash
git clone https://github.com/ArshvirSk/SentryMesh.git
cd SentryMesh
pip install -r requirements.txt
python run.py            # http://127.0.0.1:5000
```

```powershell
git clone https://github.com/ArshvirSk/SentryMesh.git
Set-Location SentryMesh
pip install -r requirements.txt
python run.py
```

Then in the UI: **Model Lab → Train Models** to run the cloud sweep (a few minutes), and **Live Detection → Start simulator** to stream traffic through the deployed winner. A trained artifact is already committed, so the simulator works immediately.

Optional: place a real dataset CSV in `data/` before starting the server — TON_IoT `train_test_network.csv` first, any CICIoT2023 partition as fallback.

### Environment variables

None required. The app reads local files only.

## API reference

| Method | Route | Purpose |
| --- | --- | --- |
| POST | `/api/train` | Start the cloud training sweep |
| GET | `/api/train/status` | Sweep progress |
| GET | `/api/models` | Candidate results |
| POST | `/api/deploy`, `/api/select` | Export / choose the deployment winner |
| GET | `/api/state` | Current edge-tier counters and live accuracy |
| POST | `/api/sim/start`, `/stop`, `/speed`, `/reset` | Simulator control |
| GET | `/api/timeseries`, `/api/window`, `/api/feed` | Chart and feed data |
| GET | `/api/devices`, `/api/device/<ip>` | Per-device forensics |

## Testing

No automated test suite is included; the evaluation harness inside the app (Model Lab) is the verification path, and its output is committed to `artifacts/training_result.json`.

## Credits

Project guide and course: CSC701 Machine Learning, University of Mumbai. Built by Arshvir Singh Kalsi ([@ArshvirSk](https://github.com/ArshvirSk)).

## License

No license file is present in this repository.

---

Built by [Arshvir Singh Kalsi](https://github.com/ArshvirSk)
