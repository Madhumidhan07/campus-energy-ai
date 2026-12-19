"""Verification tests for Phase 1 project structure, configuration, and synthetic dataset."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from backend.app.config import load_buildings_config, settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_BUILDINGS = {
    "Main Block",
    "Computer Lab",
    "Library",
    "Mechanical Block",
    "Hostel",
    "Administration Block",
}


class TestPhase1Setup(unittest.TestCase):
    """Verify folder structure, dependencies, configuration, and synthetic dataset."""

    def test_required_directories_exist(self) -> None:
        required_dirs = [
            "frontend",
            "backend",
            "ml",
            "data",
            "models",
            "notebooks",
            "tests",
            "docs",
            "config",
        ]
        for folder in required_dirs:
            self.assertTrue(
                (PROJECT_ROOT / folder).is_dir(),
                f"Missing required directory: {folder}",
            )

    def test_required_files_exist(self) -> None:
        required_files = [
            "requirements.txt",
            "README.md",
            ".gitignore",
            ".env.example",
            "docker-compose.yml",
            "Dockerfile.backend",
            "Dockerfile.frontend",
            "config/buildings.json",
            "backend/app/config.py",
            "ml/generate_synthetic_data.py",
            "frontend/package.json",
            "frontend/vite.config.js",
            "frontend/index.html",
            "data/README.md",
            "data/raw/campus_energy_synthetic.csv",
            "docs/architecture.md",
            "docs/deployment.md",
        ]
        for rel_path in required_files:
            self.assertTrue(
                (PROJECT_ROOT / rel_path).is_file(),
                f"Missing required file: {rel_path}",
            )

    def test_buildings_configuration(self) -> None:
        config = load_buildings_config(settings.buildings_config_path)
        buildings = config["buildings"]
        self.assertEqual(len(buildings), 6)
        names = {b["building_name"] for b in buildings}
        self.assertEqual(names, EXPECTED_BUILDINGS)

    def test_frontend_package_json(self) -> None:
        pkg = json.loads((PROJECT_ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
        deps = pkg.get("dependencies", {})
        for dep in ("react", "react-dom", "react-router-dom", "axios", "recharts", "lucide-react"):
            self.assertIn(dep, deps)

    def test_synthetic_dataset_integrity(self) -> None:
        csv_path = PROJECT_ROOT / "data" / "raw" / "campus_energy_synthetic.csv"
        df = pd.read_csv(csv_path)

        self.assertEqual(
            list(df.columns),
            ["timestamp", "building_id", "building_name", "energy_consumption_kwh"],
        )
        self.assertEqual(len(df), 2190)
        self.assertEqual(df["timestamp"].nunique(), 365)
        self.assertEqual(df["building_id"].nunique(), 6)
        self.assertEqual(set(df["building_name"].unique()), EXPECTED_BUILDINGS)
        self.assertFalse(df.isna().any().any())
        self.assertTrue((df["energy_consumption_kwh"] > 0).all())
        self.assertEqual(df.duplicated(subset=["timestamp", "building_id"]).sum(), 0)


if __name__ == "__main__":
    unittest.main()

