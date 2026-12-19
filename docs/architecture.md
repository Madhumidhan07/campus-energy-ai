# System Architecture — Smart Energy Consumption Forecasting for Campus Buildings

## Overview

The system follows a modular, layered architecture designed to run smoothly on a Windows 11 laptop with 8 GB RAM (Python 3.12/3.13 + Node.js 22 LTS).

```
campus-energy-forecasting/
├── config/       # Configurable building metadata & thresholds (buildings.json)
├── data/         # Raw CSVs, processed datasets, and SQLite database
├── ml/           # Synthetic generator, validation, EDA, feature engineering, Random Forest training & recursive forecasting
├── models/       # Serialized Joblib model artifacts, feature metadata, and evaluation metrics
├── backend/      # FastAPI REST API, SQLite persistence, CORS, validation, and services
├── frontend/     # React + Vite responsive dashboard (Recharts, Axios, React Router, Lucide)
├── notebooks/    # Exploratory data analysis & model experimentation notebooks
├── tests/        # Unit, ML pipeline, forecasting, and FastAPI integration tests
└── docs/         # Architecture and deployment guides
```

## Planned Data & ML Pipeline (Phases 2–3)

1. **Data Validation & Preprocessing:** Schema checks, timestamp parsing, duplicate removal, missing-value handling, negative/outlier checks, and SQLite storage.
2. **Feature Engineering:** Per-building chronological calculation of `lag_1`, `lag_7`, `rolling_mean_7`, `day_of_week`, `month`, and `is_weekend`.
3. **Chronological Split:** Per-building time-ordered 80/20 train-test split to prevent future data leakage.
4. **Model & Baseline:** `RandomForestRegressor` compared directly against a persistence baseline (`y_hat(t) = y(t-1)`), evaluated with MAE, RMSE, R², and MAPE.
5. **Recursive Forecasting:** Multi-step 1-day, 7-day, and 30-day predictions feeding each predicted value back into lag/rolling state.

