# Campus Energy AI

Smart Energy Consumption Forecasting for Campus Buildings is an end-to-end React and FastAPI application for monitoring campus building energy use, analyzing consumption patterns, and generating 1, 7 and 30-day Random Forest forecasts.

> **Synthetic demonstration dataset:** the included dataset is synthetic and is clearly labelled in the application and API. Results are for demonstration only and are not evidence of real-world campus performance.

## Objectives

- Monitor daily consumption across configurable campus buildings.
- Analyze daily, weekly, monthly and building-level patterns.
- Forecast consumption with a trained Random Forest model.
- Surface threshold alerts and rule-based recommendations.
- Support controlled dataset upload and model retraining workflows.

## Architecture

React/Vite frontend → Axios REST client → FastAPI → SQLite/dataset/model services → Random Forest Joblib artifact.

The frontend is in `frontend/`, the API and services in `backend/`, preprocessing/training code in `ml/`, the synthetic dataset in `data/raw/`, and model artifacts in `models/`.

## Features

- Eight responsive pages: Dashboard, Buildings, Energy Forecast, Analytics, Model Performance, Alerts & Recommendations, Dataset Management and About.
- Live 1, 7 and 30-day forecasts for all configured buildings.
- CSV forecast/history export.
- Lazy-loaded route chunks and Recharts visualizations.
- Loading, empty and error states.
- Dataset source and synthetic-data labelling.

## Model

- Algorithm: `RandomForestRegressor`
- One-step synthetic test MAE: 27.7905 kWh
- One-step synthetic test RMSE: 36.4176 kWh
- One-step synthetic test R²: 0.9698
- One-step synthetic test MAPE: 5.3664%
- Persistence baseline MAE: 96.9488 kWh

R² is a regression goodness-of-fit coefficient, not classification accuracy.

## Local Setup

Prerequisites: Python 3.12/3.13 and Node.js 22 LTS.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

Copy-Item .env.example .env
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```

Backend:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

## API

FastAPI documentation: `http://127.0.0.1:8000/docs`

- `GET /api/health`
- `GET /api/dashboard`
- `GET /api/buildings`
- `GET /api/history/{building_id}`
- `POST /api/forecast`
- `GET /api/analytics`
- `GET /api/model/metrics`
- `GET /api/alerts`
- `GET /api/recommendations`
- `POST /api/dataset/upload`

## Verification

```powershell
python -m unittest discover -s tests -v
cd frontend
npm.cmd run build
npm.cmd audit
```

## Public Demonstration Mode

Set `PUBLIC_DEMO_MODE=true` in the backend environment and `VITE_PUBLIC_DEMO_MODE=true` in the frontend environment for public demos. The backend rejects dataset upload/model retraining in this mode and the frontend disables the write workflow. Authentication is not implemented, so write operations must not be publicly exposed without adding authentication and authorization.

## Deployment Notes

- Backend: Render-compatible Docker deployment is prepared in `Dockerfile.backend`.
- Frontend: Vercel or a static SPA host can build `frontend/`.
- Set `VITE_API_BASE_URL` to the deployed FastAPI `/api` URL.
- Set production `CORS_ORIGINS` to exact frontend origins.
- Preserve the `@rollup/wasm-node` override for Windows/Application Control compatibility.
- Ensure Linux paths are relative to the project/container root or supplied as absolute/container-mounted paths.
- SQLite persistence depends on the hosting provider's filesystem durability and may reset on ephemeral/disposable instances. A managed database or persistent disk is required for durable updates.
- Public demo mode should use bundled/read-only data and model artifacts; uploaded data and retraining are disabled.
- No live deployment or public push is performed without approval.

## Security and Dependency Status

React Router was upgraded to 7.18.8 and the npm audit currently reports no vulnerabilities. Starlette 1.10.0's TestClient emits a deprecation warning when used with httpx 0.28.1, recommending its newer test client integration; application/test behavior remains passing, and this warning is tracked rather than hidden.

## Limitations

- Synthetic data and synthetic model metrics are not real-world performance guarantees.
- SQLite is not a durable multi-instance production datastore by default.
- Public write operations require authentication/authorization before deployment.
- No hosting provider has been configured or contacted.
