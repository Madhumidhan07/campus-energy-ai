# Campus Energy AI

**Smart Energy Consumption Forecasting for Campus Buildings**

Campus Energy AI is a full-stack analytics and forecasting application for monitoring campus-building energy consumption, exploring usage patterns, reviewing alerts, and generating short- and medium-horizon forecasts with a Random Forest model.

> **Synthetic-data disclosure:** the original/project dataset is synthetic. It is intended for portfolio demonstration and application validation, not as evidence of real-world campus performance.

## Live Demo

- **Frontend:** [https://campus-energy-ai-ebon.vercel.app/](https://campus-energy-ai-ebon.vercel.app/)
- **Backend:** [https://campus-energy-ai.onrender.com](https://campus-energy-ai.onrender.com)
- **API documentation:** [https://campus-energy-ai.onrender.com/docs](https://campus-energy-ai.onrender.com/docs)

Render free-tier services may experience cold-start delays. Uploaded/runtime storage on ephemeral hosting may not persist across restarts or redeployments.

## Problem Statement

Campus operators need an accessible way to review historical building consumption and estimate near-term demand. Spreadsheet-only workflows can make trends, building comparisons, threshold alerts, and forecast horizons difficult to inspect consistently.

Campus Energy AI provides a web dashboard and REST API to organize those workflows, while clearly identifying that the supplied demonstration dataset is synthetic.

## Project Objectives

- Present daily campus and building-level energy usage clearly.
- Analyze daily, weekly, monthly, building-wise and peak-consumption patterns.
- Generate recursive 1-, 7-, and 30-day forecasts.
- Compare Random Forest predictions with a persistence baseline.
- Surface threshold-based alerts and rule-based recommendations.
- Support controlled dataset validation and retraining in local/development deployments.
- Persist active dataset metadata and expose it through the application and API.

## Key Features

- Responsive React dashboard for campus KPIs and recent alerts.
- Building history and configurable 90-day views.
- Recursive energy forecasts for 1, 7 and 30 days.
- Analytics for daily, weekly, monthly and building-wise consumption.
- Model performance page with evaluation and baseline information.
- Alerts and rule-based energy-saving recommendations.
- CSV export for forecast and history data.
- Dataset Management page for local CSV validation, upload status and active-dataset metadata.
- Persistent active-dataset metadata in SQLite.
- Public demonstration mode that disables dataset writes and retraining.
- Loading, empty and error states in the frontend.

## Technology Stack

### Frontend

![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-6-646CFF?logo=vite&logoColor=white)
![React Router](https://img.shields.io/badge/React_Router-7-CA4245?logo=reactrouter&logoColor=white)
![Recharts](https://img.shields.io/badge/Recharts-2.15-22C55E)
![Axios](https://img.shields.io/badge/Axios-1.7-5A29E4)

### Backend and Data

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2+-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)

### Deployment

![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Render-000000?logo=render&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-000000?logo=vercel&logoColor=white)

## System Architecture

```mermaid
flowchart LR
    U[User / Recruiter] --> F[React and Vite frontend]
    F -->|Axios REST requests| A[FastAPI backend]
    A --> D[SQLite active records and dataset metadata]
    A --> S[Dataset validation and preprocessing]
    S --> M[Random Forest training and inference]
    M --> O[Forecasts, metrics and model artifacts]
    D --> P[Dashboard, analytics, buildings and alerts]
    O --> F
    P --> F
```

The frontend is deployed as a static SPA, while the backend is packaged as a Docker web service. Runtime application services read SQLite records and serialized model artifacts.

## Machine Learning Workflow

1. Validate and preprocess the raw CSV.
2. Parse timestamps and normalize the expected campus-building schema.
3. Remove duplicates and handle configured missing/invalid data checks.
4. Construct per-building chronological features.
5. Create an 80/20 time-ordered split to reduce future-data leakage.
6. Train `RandomForestRegressor`.
7. Evaluate one-step predictions and recursive 7/30-day historical backtests.
8. Persist model, feature metadata and metrics artifacts.
9. Serve forecasts through the FastAPI forecast service.

## Random Forest Regressor

The project uses scikit-learn's `RandomForestRegressor`, an ensemble of decision trees. For this application, lag, rolling-average, calendar and building features are used to estimate daily energy consumption.

The committed production configuration records 150 estimators, maximum depth 12, minimum leaf size 2, random state 42 and 2 parallel jobs. Random Forest is a useful baseline for this project because it can model nonlinear relationships and interactions between engineered features.

## Dataset Description

The original/project dataset is **synthetic**:

- 365 calendar days
- 6 configured buildings
- 2,190 rows
- A 2025-12-18 to 2026-12-18 raw-data range in the committed synthetic CSV

The application clearly labels synthetic datasets and synthetic model results.

| Column | Description |
|---|---|
| `timestamp` | Daily observation date |
| `building_id` | Building identifier, such as `BLD-01` |
| `building_name` | Human-readable building name |
| `energy_consumption_kwh` | Daily energy consumption in kWh |

Uploads are expected to follow the supported CSV schema and backend validation rules. The local upload limit is configured with `MAX_UPLOAD_MB` (10 MB in the example configuration).

## Production Model Evaluation

The following values are read from the committed [models/metrics.json](models/metrics.json). The original/project dataset and these synthetic results must not be interpreted as real-world performance.

### One-step evaluation

The one-step evaluation uses observed prior lags and is distinct from recursive multi-day forecasts.

| Metric | Random Forest | Persistence baseline |
|---|---:|---:|
| MAE (kWh) | 20.4207 | 38.4441 |
| RMSE (kWh) | 25.9490 | 53.9957 |
| R² | 0.9719 | 0.8785 |
| MAPE (%) | 4.1044 | 8.0940 |

- Test samples: 432
- Test window: 2026-10-08 to 2026-12-18
- MAPE excludes/has no zero actual values in this evaluation.

R² is a goodness-of-fit statistic for regression, not classification accuracy.

### Recursive historical backtesting

These are separate multi-day backtests and should not be compared directly to the one-step table as if they were the same task.

| Horizon | Random Forest MAE | Random Forest RMSE | Random Forest R² | Random Forest MAPE | Flat persistence MAE |
|---|---:|---:|---:|---:|---:|
| 7 days | 21.0064 kWh | 26.8955 kWh | 0.9697 | 4.2126% | 38.2695 kWh |
| 30 days | 24.8436 kWh | 31.9311 kWh | 0.9572 | 4.9845% | 39.7093 kWh |

The committed metrics file defines 10 origins for the 7-day backtest and 4 origins for the 30-day backtest. It does not contain a separate committed recursive 1-day historical-backtest table. The application's live forecast endpoint supports a 1-day horizon, while the 1-day forecast should not be presented as having a separate 1-day recursive backtest score unless added and committed later.

## Forecasting Horizons

- **1 day:** the forecast API supports a one-day horizon and produces recursive next-day forecasts.
- **7 days:** recursive forecasts and committed 7-day historical-backtesting metrics are available.
- **30 days:** recursive forecasts and committed 30-day historical-backtesting metrics are available.

For recursive forecasts, predicted values are fed back into subsequent lag/rolling feature calculations. Forecast uncertainty and cumulative error generally need to be considered for longer horizons.

## Project Folder Structure

```text
campus-energy-ai/
├── backend/
│   └── app/
│       ├── routes/
│       ├── services/
│       ├── database.py
│       └── main.py
├── config/
├── data/
│   ├── raw/
│       └── campus_energy_synthetic.csv
│   └── processed/
├── docs/
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vercel.json
├── ml/
├── models/
│   └── evaluation_charts/
├── tests/
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── render.yaml
└── requirements.txt
```

## Local Installation and Execution — Windows

### Prerequisites

- Windows 11
- Python 3.12 or 3.13
- Node.js 22 LTS
- npm

### 1. Clone and create a virtual environment

```powershell
git clone https://github.com/Madhumidhan07/campus-energy-ai.git
cd campus-energy-ai

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Configure environment variables

```powershell
Copy-Item .env.example .env
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```

For local development, keep `PUBLIC_DEMO_MODE=false` in the root `.env` and `VITE_PUBLIC_DEMO_MODE=false` in `frontend/.env`. The frontend example should use `http://127.0.0.1:8000/api`.

### 3. Start the backend

From the repository root:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

API documentation will be available at `http://127.0.0.1:8000/docs`.

### 4. Start the frontend

Open another terminal:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

The Vite development server is configured for `http://127.0.0.1:5173`.

## API Endpoints

All application routes use the `/api` prefix.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service/database/model health |
| GET | `/api/dashboard` | Dashboard KPIs |
| GET | `/api/buildings` | Configured buildings |
| GET | `/api/history/{building_id}?days=90` | Building history |
| POST | `/api/forecast` | 1-, 7- or 30-day forecast |
| GET | `/api/analytics` | Consumption analytics |
| GET | `/api/model/metrics` | Committed model metrics |
| GET | `/api/alerts` | Threshold-based alerts |
| GET | `/api/recommendations` | Rule-based recommendations |
| GET | `/api/dataset` | Active persisted dataset metadata |
| POST | `/api/dataset/upload` | Validated upload and local retraining |

## Render and Vercel Deployment

### Render backend

The repository includes [render.yaml](render.yaml) and [Dockerfile.backend](Dockerfile.backend).

- Render service type: Docker web service
- Dockerfile: `./Dockerfile.backend`
- Example public demo setting: `PUBLIC_DEMO_MODE=true`
- Configure `CORS_ORIGINS` to the exact Vercel frontend origin.
- Ensure required data/config/model artifacts are included in the image.
- Free Render instances can cold-start slowly.
- Render ephemeral filesystem/storage may not preserve SQLite or uploaded artifacts across restarts/redeployments. Durable persistent disks or a managed database and durable artifact strategy are needed for persistence.

### Vercel frontend

The frontend includes [frontend/vercel.json](frontend/vercel.json) for SPA routing.

- Import the repository and set the project/root directory to `frontend`.
- Set `VITE_API_BASE_URL` to the deployed backend `/api` URL.
- Set `VITE_PUBLIC_DEMO_MODE=true` for the public demo.
- Use the Vite build output configuration supplied by the project.

## Public Demonstration Mode and Local Dataset Upload

Dataset upload and model retraining are intentionally disabled in public demonstration mode.

- Backend: set `PUBLIC_DEMO_MODE=true`.
- Frontend: set `VITE_PUBLIC_DEMO_MODE=true`.
- The backend returns 403 for upload/retraining requests in public demo mode.
- The frontend disables the Dataset Management write workflow.

For local/development use:

1. Set public-demo variables to `false`.
2. Start the backend and frontend.
3. Open Dataset Management.
4. Choose a UTF-8 CSV following the supported schema.
5. Upload and retrain locally.

The backend validates file type, size, UTF-8 encoding and dataset/model requirements. This README does not enable public uploads: authentication and authorization are required before exposing write operations publicly.

## Project Screenshots

No application UI screenshots are currently captured in this repository or verified in the supplied project context. The live frontend is linked above; maintainers should add screenshots only after capturing the deployed or locally running application.

Repository model visualizations are available under [models/evaluation_charts/](models/evaluation_charts/) and can document model behavior, but they are not substitutes for application UI screenshots.

## Testing and Validation

Run Python tests from the repository root:

```powershell
python -m pytest -q
```

Run the frontend build:

```powershell
cd frontend
npm.cmd run build
```

Docker Compose development preview:

```powershell
docker compose up --build
```

Current repository test status observed during documentation verification:

- Frontend production build: passed.
- Python suite: 30 passed and 1 failed.
- The remaining failure hard-codes 27.7905 kWh for Random Forest MAE, while the committed [models/metrics.json](models/metrics.json) reports 20.4207 kWh. The test fixture/assertion needs alignment with the actual committed production metrics or a controlled expected-metrics update.
- Starlette TestClient emits a known httpx deprecation warning in the current environment.
- Browser-navigation, browser-refresh and target-host persistence should receive shared-browser/manual verification in the deployment environment.

## Limitations and Future Enhancements

- Synthetic data cannot establish real-world campus performance.
- SQLite and ephemeral hosting may not provide durable production persistence.
- Public write operations need authentication and authorization.
- Recursive forecast accuracy and uncertainty should be evaluated more rigorously.
- The project should add a separate committed 1-day recursive backtest if 1-day metrics are required.
- Browser screenshots and browser-level regression evidence are not yet verified in this repository.
- Useful future work includes managed database/object storage, model monitoring, scheduled retraining, role-based access, data drift monitoring and confidence intervals.

## Author

**Madhumidhan**

- GitHub: [Madhumidhan07](https://github.com/Madhumidhan07)

## Repository

[https://github.com/Madhumidhan07/campus-energy-ai](https://github.com/Madhumidhan07/campus-energy-ai)
