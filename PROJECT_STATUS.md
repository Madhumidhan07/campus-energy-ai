# PROJECT STATUS

## Project

Campus Energy AI — Smart Energy Consumption Forecasting for Campus Buildings

## Repository

- Local project path: `C:\Users\ADMIN\Desktop\energy-forecasting`
- GitHub: https://github.com/Madhumidhan07/campus-energy-ai
- Live frontend: https://campus-energy-ai-ebon.vercel.app/
- Live backend: https://campus-energy-ai.onrender.com
- API docs: https://campus-energy-ai.onrender.com/docs

No automatic commit or push is performed for repository documentation or application work.

## Technology

- Frontend: React 18, Vite, Axios, Recharts, React Router 7, Lucide React
- Backend: FastAPI, Python
- Machine learning: Random Forest Regressor
- Persistence: SQLite
- Data: synthetic CSV
- Deployment preparation: Docker, Render and Vercel

## Completed Work

- Synthetic dataset, preprocessing and feature engineering workflow.
- Random Forest training and serialized model artifacts.
- FastAPI health, dashboard, buildings/history, forecast, analytics, metrics, alerts/recommendations and dataset routes.
- React dashboard pages and responsive application shell.
- Public demonstration-mode backend guard and frontend write restrictions.
- Dataset upload validation, staged retraining and artifact/database promotion.
- Five-minute dataset upload timeout only for the upload endpoint.
- Duplicate dataset upload prevention while a request is in progress.
- Active dataset metadata persistence in SQLite and `GET /api/dataset`.
- Dataset Management active-dataset fetch and persisted metadata display.
- Frontend dataset-upload refresh events for mounted API-backed pages.
- Render and Vercel deployment configuration files.
- Portfolio README with live links, architecture, metrics and Windows setup instructions.

## Synthetic Dataset and Metrics

The original/project dataset is synthetic: 365 days across 6 buildings, 2,190 committed raw records.

Committed production [models/metrics.json](models/metrics.json) records:

- One-step Random Forest MAE: 20.4207 kWh
- One-step Random Forest RMSE: 25.9490 kWh
- One-step Random Forest R²: 0.9719
- One-step Random Forest MAPE: 4.1044%
- Recursive 7-day Random Forest MAE: 21.0064 kWh
- Recursive 30-day Random Forest MAE: 24.8436 kWh

These metrics describe synthetic demonstration data. One-step evaluation uses observed prior lags and is not the same task as recursive multi-day forecasting.

The metrics file does not contain a separate committed recursive 1-day historical-backtest table, although the live forecast API supports a 1-day horizon.

## Verification Status

### Passed

- Frontend production build passed.
- Dataset upload and active-dataset persistence focused test passed.
- Synthetic live upload/retraining completed successfully in isolated testing.
- Backend active-dataset metadata remained available after restart in local verification.
- Production dataset/database/model artifacts were backed up and restored during persistence testing.

### Automated Test Result

- Python suite observed: 30 passed, 1 failed.
- The remaining failure hard-codes expected Random Forest MAE 27.7905 kWh in `tests/test_api.py`, while committed `models/metrics.json` reports 20.4207 kWh.
- Starlette TestClient emits a known httpx deprecation warning.

The metric assertion needs alignment or a controlled metrics-update workflow; documentation-only updates should not change it silently.

### Remaining Verification

- Perform shared-browser navigation verification:
  - Dataset Management → Dashboard/another page → Dataset Management.
  - Browser refresh.
  - Local backend restart.
- Verify target Vercel/Render CORS and live cold-start behavior.
- Verify live persistence behavior against the hosting provider's storage durability.
- Reconcile the stale test metric fixture with committed production metrics.
- Complete targeted React Router/browser regression testing.
- Capture application UI screenshots for the README if the project maintainer wants them added.

## Public Demonstration Mode

- Backend: `PUBLIC_DEMO_MODE=true` disables dataset upload and model retraining with HTTP 403.
- Frontend: `VITE_PUBLIC_DEMO_MODE=true` disables the write workflow.
- Authentication and authorization are not implemented.
- Public write operations must not be enabled without adding access control.

## Deployment Notes

- Render free-tier services may cold-start and take additional time to become responsive.
- Render ephemeral storage may lose SQLite/runtime uploads across restarts or redeployments.
- Durable SQLite or managed database/object storage and durable model/artifact storage should be used when persistence is required.
- Vercel needs the deployed backend `/api` base URL and public-demo environment setting.
- Render CORS must match the exact deployed Vercel origin.
- The Docker/Render deployment includes required project artifacts, subject to repository and provider configuration.

## Known Issues and Limitations

- Synthetic data is not real-world performance evidence.
- The remaining Python test is stale relative to committed metrics.
- Browser automation evidence was not available in the supplied session context.
- SQLite durability depends on hosting filesystem/provider behavior.
- Public write operations require authentication and authorization.
- Confidence intervals and formal forecast uncertainty are not documented as implemented features.
