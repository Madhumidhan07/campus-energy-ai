# Deployment Guide

This guide covers local Windows 11 execution and containerized deployment using Docker Compose.

## Local Windows 11 Execution (Development)

1. **Environment variables:**
   Copy `.env.example` to `.env`, `backend/.env.example` to `backend/.env`, and `frontend/.env.example` to `frontend/.env`.
2. **Python dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
3. **Generate synthetic dataset (Phase 1):**
   ```powershell
   python -m ml.generate_synthetic_data
   ```
4. **Train model (available after Phase 3):**
   Train the Random Forest model before starting the backend API.
5. **Run FastAPI backend (available after Phase 4):**
   ```powershell
   python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
6. **Run React frontend (available after Phase 5):**
   ```powershell
   cd frontend
   npm.cmd install
   npm.cmd run dev
   ```

## Docker Compose Deployment (Production Preview)

Ensure the trained model exists in `models/` before building containers:

```powershell
docker compose up --build -d
```

- Frontend (Nginx): `http://localhost`
- Backend API (FastAPI): `http://localhost:8000/docs`

