"""Automated FastAPI TestClient suite for all Phase 4 REST API endpoints."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.utils import ModelArtifactManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "processed_energy.csv"
RAW_SYNTHETIC_CSV = PROJECT_ROOT / "data" / "raw" / "campus_energy_synthetic.csv"
MODELS_DIR = PROJECT_ROOT / "models"


class TestFastAPIBackend(unittest.TestCase):
    """End-to-end API tests using isolated temporary SQLite DB and TestClient."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "test_campus.db"
        self.app = create_app(db_path=self.db_path)
        self.client_ctx = TestClient(self.app)
        self.client = self.client_ctx.__enter__()

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_health_and_database_initialization(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["database_ready"])
        self.assertEqual(data["record_count"], 2190)
        self.assertTrue(data["model_ready"])
        self.assertTrue(data["dataset"]["is_synthetic"])

    def test_swagger_docs_and_cors_header(self) -> None:
        docs_resp = self.client.get("/docs")
        self.assertEqual(docs_resp.status_code, 200)

        cors_resp = self.client.get(
            "/api/health",
            headers={"Origin": "http://localhost:5173"},
        )
        self.assertEqual(
            cors_resp.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )

    def test_dashboard_endpoint(self) -> None:
        resp = self.client.get("/api/dashboard")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["building_count"], 6)
        self.assertEqual(data["latest_date"], "2026-12-17")
        self.assertGreater(data["total_energy_consumption_kwh"], 0)
        self.assertGreater(data["latest_daily_consumption_kwh"], 0)
        self.assertTrue(data["model_ready"])
        self.assertEqual(data["tomorrow_forecast_date"], "2026-12-18")
        self.assertGreater(data["tomorrow_forecast_kwh"], 0)
        self.assertEqual(len(data["building_stats"]), 6)

    def test_buildings_and_history_endpoints(self) -> None:
        bld_resp = self.client.get("/api/buildings")
        self.assertEqual(bld_resp.status_code, 200)
        bld_data = bld_resp.json()
        self.assertEqual(bld_data["building_count"], 6)
        self.assertEqual(len(bld_data["buildings"]), 6)

        hist_resp = self.client.get("/api/history/BLD-01?days=30")
        self.assertEqual(hist_resp.status_code, 200)
        hist_data = hist_resp.json()
        self.assertEqual(hist_data["building_id"], "BLD-01")
        self.assertEqual(hist_data["building_name"], "Main Block")
        self.assertEqual(hist_data["record_count"], 30)
        self.assertEqual(len(hist_data["history"]), 30)

        bad_resp = self.client.get("/api/history/BLD-999")
        self.assertEqual(bad_resp.status_code, 404)

    def test_forecast_valid_and_invalid_inputs(self) -> None:
        for horizon in (1, 7, 30):
            resp = self.client.post(
                "/api/forecast",
                json={"building_id": "BLD-01", "forecast_days": horizon},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["building_id"], "BLD-01")
            self.assertEqual(data["forecast_days"], horizon)
            self.assertEqual(len(data["forecasts"]), horizon)
            self.assertEqual(data["forecast_start_date"], "2026-12-18")
            self.assertGreater(data["total_predicted_kwh"], 0)
            self.assertEqual(data["model_info"]["model_type"], "RandomForestRegressor")

        invalid_bld = self.client.post(
            "/api/forecast",
            json={"building_id": "BLD-UNKNOWN", "forecast_days": 7},
        )
        self.assertEqual(invalid_bld.status_code, 404)

        invalid_days = self.client.post(
            "/api/forecast",
            json={"building_id": "BLD-01", "forecast_days": 14},
        )
        self.assertEqual(invalid_days.status_code, 422)

    def test_analytics_metrics_alerts_and_recommendations(self) -> None:
        an_resp = self.client.get("/api/analytics")
        self.assertEqual(an_resp.status_code, 200)
        an_data = an_resp.json()
        self.assertEqual(len(an_data["daily_summary"]), 365)
        self.assertEqual(len(an_data["building_wise_consumption"]), 6)
        self.assertIn("peak_campus_day", an_data["peak_consumption"])

        met_resp = self.client.get("/api/model/metrics")
        self.assertEqual(met_resp.status_code, 200)
        met_data = met_resp.json()
        self.assertTrue(met_data["is_synthetic_dataset"])
        rf_overall = met_data["one_step_evaluation"]["overall"]["random_forest"]
        self.assertAlmostEqual(rf_overall["mae"], 27.7905, places=3)
        self.assertAlmostEqual(rf_overall["r2"], 0.9698, places=4)

        al_resp = self.client.get("/api/alerts")
        self.assertEqual(al_resp.status_code, 200)
        self.assertIn("alerts", al_resp.json())

        rec_resp = self.client.get("/api/recommendations")
        self.assertEqual(rec_resp.status_code, 200)
        rec_data = rec_resp.json()
        self.assertGreater(rec_data["recommendation_count"], 0)
        self.assertIn("No energy or cost savings are claimed", rec_data["disclaimer"])

    def test_missing_model_artifacts_returns_503(self) -> None:
        empty_models_dir = self.tmp_dir / "empty_models"
        empty_models_dir.mkdir(parents=True, exist_ok=True)
        missing_app = create_app(
            db_path=self.tmp_dir / "missing_model.db",
            models_dir=empty_models_dir,
            manager=ModelArtifactManager(
                model_path=empty_models_dir / "energy_model.joblib",
                metrics_path=empty_models_dir / "metrics.json",
            ),
        )
        with TestClient(missing_app) as c:
            f_resp = c.post(
                "/api/forecast",
                json={"building_id": "BLD-01", "forecast_days": 7},
            )
            self.assertEqual(f_resp.status_code, 503)

            m_resp = c.get("/api/model/metrics")
            self.assertEqual(m_resp.status_code, 503)

            # Dashboard still responds cleanly with model_ready=False
            d_resp = c.get("/api/dashboard")
            self.assertEqual(d_resp.status_code, 200)
            self.assertFalse(d_resp.json()["model_ready"])

    def test_dataset_upload_invalid_preserves_state_and_valid_retrains(self) -> None:
        # Use an isolated copy of processed CSV & models so repo artifacts are not altered
        iso_processed = self.tmp_dir / "processed_energy.csv"
        shutil.copy2(PROCESSED_CSV, iso_processed)
        iso_models = self.tmp_dir / "models"
        shutil.copytree(MODELS_DIR, iso_models)

        iso_app = create_app(
            db_path=self.tmp_dir / "upload_test.db",
            processed_csv_path=iso_processed,
            models_dir=iso_models,
        )
        with TestClient(iso_app) as c:
            # 1. Invalid CSV upload (negative energy) must return 422 and preserve 2,190 rows
            bad_csv = (
                "timestamp,building_id,building_name,energy_consumption_kwh\n"
                "2026-01-01,BLD-01,Main Block,-50.0\n"
            ).encode("utf-8")
            bad_resp = c.post(
                "/api/dataset/upload",
                files={"file": ("bad.csv", bad_csv, "text/csv")},
            )
            self.assertEqual(bad_resp.status_code, 422)
            self.assertEqual(c.get("/api/health").json()["record_count"], 2190)

            # 2. Non-CSV upload must return 400
            txt_resp = c.post(
                "/api/dataset/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(txt_resp.status_code, 400)

            # 3. Valid CSV upload (subset of 30 days across all 6 buildings = 180 rows)
            df_full = pd.read_csv(RAW_SYNTHETIC_CSV)
            latest_30_dates = sorted(df_full["timestamp"].unique())[-30:]
            df_sub = df_full.loc[df_full["timestamp"].isin(latest_30_dates)].copy()
            valid_bytes = df_sub.to_csv(index=False).encode("utf-8")

            ok_resp = c.post(
                "/api/dataset/upload",
                files={"file": ("campus_real_30d.csv", valid_bytes, "text/csv")},
                data={"is_synthetic": "false"},
            )
            self.assertEqual(ok_resp.status_code, 200)
            up_data = ok_resp.json()
            self.assertEqual(up_data["status"], "success")
            self.assertFalse(up_data["dataset"]["is_synthetic"])
            self.assertEqual(up_data["dataset"]["row_count"], 180)
            self.assertEqual(c.get("/api/health").json()["record_count"], 180)
            active_resp = c.get("/api/dataset")
            self.assertEqual(active_resp.status_code, 200)
            active = active_resp.json()
            self.assertEqual(active["filename"], "campus_real_30d.csv")
            self.assertEqual(active["row_count"], 180)
            self.assertEqual(active["building_count"], 6)
            self.assertEqual(active["date_start"], up_data["dataset"]["date_start"])
            self.assertEqual(active["date_end"], up_data["dataset"]["date_end"])
            self.assertIsNotNone(active["uploaded_at_utc"])

            # A newly created app using the same SQLite database retains active metadata.
            c.close()
            restart_app = create_app(
                db_path=self.tmp_dir / "upload_test.db",
                processed_csv_path=iso_processed,
                models_dir=iso_models,
            )
            with TestClient(restart_app) as restarted:
                restarted_active = restarted.get("/api/dataset").json()
                self.assertEqual(restarted_active["filename"], "campus_real_30d.csv")
                self.assertEqual(restarted_active["row_count"], 180)


if __name__ == "__main__":
    unittest.main()

