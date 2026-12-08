# SpaceGuard AI

**Spacecraft Telemetry Anomaly Detection and Monitoring Platform**

SpaceGuard AI is an experimental spacecraft telemetry monitoring platform built around the NASA SMAP/MSL anomaly-detection benchmark. It analyzes multivariate telemetry, identifies unusual behavior, groups anomaly points into events, and presents the results through an interactive web dashboard.

The project combines a statistical anomaly-detection pipeline, a FastAPI backend, a React dashboard, and SQLite-based detection history.

> **Research note:** The current statistical detector is an experimental baseline, not a production spacecraft fault-detection system. Its measured P-1 point-level F1 score is 24.71%.

## Features

- **Telemetry analysis:** Upload a channel's NumPy `.npy` telemetry file for analysis.
- **Statistical anomaly detection:** Detect unusual changes in rolling telemetry statistics.
- **Event grouping:** Group nearby anomaly points into events.
- **Feature contributions:** Identify features contributing to an event's anomaly score.
- **Interactive dashboard:** Explore telemetry, anomaly scores, thresholds and detection summaries.
- **Anomaly explorer:** Search, filter and inspect detected events.
- **Detection history:** Save and revisit previous detection reports.
- **Report export:** Export detection reports as JSON and event details as CSV.
- **Dataset explorer:** Explore the SMAP/MSL dataset structure and the P-1 research case study.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Data processing | NumPy, Pandas |
| Anomaly detection | Statistical signal analysis |
| Backend API | FastAPI, Pydantic |
| Database | SQLite |
| Frontend | React, TypeScript |
| Build tooling | Vite |
| Charts | Recharts |
| Testing | Pytest, HTTPX |

## System Architecture

```mermaid
flowchart TD
    A["NASA SMAP / MSL Telemetry"] --> B["Upload .npy file"]
    B --> C["FastAPI Backend"]
    C --> D["Statistical Detection Pipeline"]
    D --> E["Signal Calculation"]
    E --> F["Validation-based Calibration"]
    F --> G["Anomaly Scoring"]
    G --> H["Event Grouping"]
    H --> I["Detection Report"]
    I --> J["SQLite Report Storage"]
    I --> K["React Dashboard"]
    J --> L["Detection History"]
    L --> K
    K --> M["JSON / CSV Export"]
```

### Detection Pipeline

1. **Input:** A telemetry channel is uploaded as a NumPy array.
2. **Signal calculation:** Rolling statistical signals measure changes in telemetry behavior.
3. **Calibration:** Feature-level thresholds are calibrated using validation telemetry.
4. **Anomaly scoring:** Normalized statistical signals are combined into an anomaly score.
5. **Event grouping:** Nearby anomaly points are grouped into events.
6. **Feature analysis:** Dominant and contributing features are recorded.
7. **Report generation:** Summary metrics, events, scores and chart data are assembled.
8. **Persistence:** The report is saved in SQLite and made available to the frontend.

The current primary detector uses statistical signals. An LSTM-based prediction experiment was also explored, but it is not the primary detector.

## Research Dataset

The project uses the NASA SMAP/MSL spacecraft telemetry anomaly-detection benchmark.

The dataset contains:
- Multivariate telemetry channels.
- Training and test observations.
- Channel-specific feature dimensions.
- Annotated anomaly intervals.

Each channel is analyzed independently because channels can have different numbers of features.

### P-1 Research Case Study

The initial evaluation focuses on channel **P-1**, from the SMAP spacecraft.

| Property | Value |
|---|---:|
| Spacecraft | SMAP |
| Channel | P-1 |
| Training observations | 2,872 |
| Test observations | 8,505 |
| Features | 25 |
| Detection window | 30 |

## P-1 Baseline Results

The current experimental statistical detector produced the following test results:

| Metric | Result |
|---|---:|
| Precision | 24.03% |
| Recall | 25.43% |
| F1 score | 24.71% |
| Detected observations | 795 |
| Detected events | 56 |
| Detection rate | 9.35% |

All three annotated anomaly intervals contained at least one detection. Eleven detected events overlapped the annotated intervals; 45 detected events fell outside them.

Events outside annotated intervals cannot automatically be considered false positives because the dataset annotations may not cover every genuine anomaly.

### Important Limitations

- The reported metrics are from P-1, not a completed evaluation across all channels.
- The current point-level F1 score is low.
- Unmatched detections may include unannotated anomalies.
- The annotation interval endpoint convention has not been independently verified.
- Different telemetry features may need different detection strategies.
- The detector is experimental and has not been validated for operational spacecraft use.

Threshold calibration uses validation telemetry. Test annotations are reserved for evaluation rather than threshold tuning.

## Project Structure

```text
SpaceGuard-AI/
│
├── backend/
│   ├── database.py
│   ├── main.py
│   ├── schemas.py
│   └── service.py
│
├── data/
│   ├── external/
│   │   └── labeled_anomalies.csv
│   ├── raw/
│   └── processed/
│
├── experiments/
│   ├── event_plots/
│   └── P1_DETECTION_FINDINGS.md
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── App.tsx
│   │   ├── App.css
│   │   └── index.css
│   └── package.json
│
├── src/
│   ├── data/
│   ├── detection/
│   ├── evaluation/
│   └── models/
│
├── tests/
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd SpaceGuard-AI
```

### 2. Set up the Python environment

**Windows:**

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Start the backend

From the project root:

```cmd
uvicorn backend.main:app --reload
```

The API will be available at:

- API: `http://127.0.0.1:8000`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 4. Start the frontend

Open a second terminal:

```cmd
cd frontend
npm install
npm run dev
```

Open the local frontend URL printed by Vite, normally:

`http://localhost:5173`

Keep both development servers running while using the application.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API root |
| GET | `/health` | Health check |
| POST | `/detect` | Upload telemetry and run detection |
| GET | `/reports` | List saved detection reports |
| GET | `/reports/{report_id}` | Retrieve a complete saved report |

Interactive API documentation is available at `/docs`.

## Testing

Run the backend test suite from the project root:

```cmd
pytest
```

Build the frontend:

```cmd
cd frontend
npm run build
```

## Report Storage and Export

Detection reports are stored locally in `spaceguard.db`.

The application supports:
- Browsing saved detection records.
- Opening an individual report.
- Inspecting its event details.
- Exporting the selected report as JSON.
- Exporting its events as CSV.

The local database is intentionally excluded from Git. It is created when the backend initializes.

## Current Development Status

- [x] Dataset exploration and validation
- [x] P-1 statistical detection baseline
- [x] Anomaly event grouping
- [x] Feature contribution analysis
- [x] FastAPI backend
- [x] React dashboard and navigation
- [x] Telemetry upload and visualization
- [x] Detection history with SQLite
- [x] JSON and CSV report export
- [x] Backend test suite
- [ ] Broader multi-channel evaluation
- [ ] Improved detection performance
- [ ] Deployment and production hardening

## Future Work

- Evaluate the detector across more SMAP and MSL channels.
- Investigate feature-specific detection strategies.
- Improve anomaly scoring and reduce false alerts.
- Compare statistical methods with machine-learning approaches.
- Add deployment, monitoring and reproducibility support.

---

**SpaceGuard AI** — Exploring anomaly detection for spacecraft telemetry.
