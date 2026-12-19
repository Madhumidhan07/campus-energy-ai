"""SQLite database management for campus buildings, energy records, and upload metadata."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from backend.app.config import load_buildings_config, settings


@contextmanager
def get_db_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row dictionary access and foreign keys enabled."""
    target = db_path or settings.sqlite_db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS buildings (
            building_id TEXT PRIMARY KEY,
            building_name TEXT NOT NULL,
            category TEXT NOT NULL,
            floor_area_sqm REAL NOT NULL,
            base_load_kwh REAL NOT NULL,
            alert_threshold_kwh REAL NOT NULL,
            description TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS energy_records (
            building_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            building_name TEXT NOT NULL,
            energy_consumption_kwh REAL NOT NULL CHECK (energy_consumption_kwh >= 0),
            PRIMARY KEY (building_id, timestamp),
            FOREIGN KEY (building_id) REFERENCES buildings(building_id)
        );

        CREATE INDEX IF NOT EXISTS idx_energy_timestamp
            ON energy_records(timestamp);

        CREATE TABLE IF NOT EXISTS dataset_uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            is_synthetic INTEGER NOT NULL,
            dataset_label TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            building_count INTEGER NOT NULL,
            date_start TEXT NOT NULL,
            date_end TEXT NOT NULL,
            uploaded_at_utc TEXT NOT NULL
        );
        """
    )


def _sync_buildings_table(conn: sqlite3.Connection, config_path: Path) -> None:
    cfg = load_buildings_config(config_path)
    rows = [
        (
            str(b["building_id"]),
            str(b["building_name"]),
            str(b.get("category", "Campus Building")),
            float(b.get("floor_area_sqm", 1000.0)),
            float(b.get("base_load_kwh", 500.0)),
            float(b.get("alert_threshold_kwh", 1000.0)),
            str(b.get("description", "")),
        )
        for b in cfg["buildings"]
    ]
    conn.executemany(
        """
        INSERT OR REPLACE INTO buildings (
            building_id, building_name, category, floor_area_sqm,
            base_load_kwh, alert_threshold_kwh, description
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def init_db(
    db_path: Path | None = None,
    config_path: Path | None = None,
    processed_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Initialize SQLite schema and seed from processed_energy.csv if empty."""
    resolved_db = db_path or settings.sqlite_db_path
    resolved_cfg = config_path or settings.buildings_config_path
    resolved_csv = processed_csv_path or settings.processed_csv_path

    with get_db_connection(resolved_db) as conn:
        with conn:
            _create_schema(conn)
            _sync_buildings_table(conn, resolved_cfg)

            existing_count = int(
                conn.execute("SELECT COUNT(*) FROM energy_records").fetchone()[0]
            )
            seeded = False
            if existing_count == 0 and resolved_csv.is_file():
                df = pd.read_csv(resolved_csv)
                if not df.empty:
                    df = df.drop_duplicates(subset=["building_id", "timestamp"], keep="last")
                    records = [
                        (
                            str(row["building_id"]),
                            str(row["timestamp"]),
                            str(row["building_name"]),
                            float(row["energy_consumption_kwh"]),
                        )
                        for _, row in df.iterrows()
                    ]
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO energy_records (
                            building_id, timestamp, building_name, energy_consumption_kwh
                        ) VALUES (?, ?, ?, ?)
                        """,
                        records,
                    )

                    is_synthetic = True
                    dataset_label = "Synthetic Demonstration Dataset (365 days, 6 buildings)"
                    pre_report = resolved_csv.parent / "preprocessing_report.json"
                    if pre_report.is_file():
                        report_data = json.loads(pre_report.read_text(encoding="utf-8"))
                        is_synthetic = bool(report_data.get("is_synthetic_dataset", True))
                        dataset_label = str(report_data.get("dataset_label", dataset_label))

                    conn.execute(
                        """
                        INSERT INTO dataset_uploads (
                            filename, is_synthetic, dataset_label, row_count,
                            building_count, date_start, date_end, uploaded_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            resolved_csv.name,
                            int(is_synthetic),
                            dataset_label,
                            int(len(df)),
                            int(df["building_id"].nunique()),
                            str(df["timestamp"].min()),
                            str(df["timestamp"].max()),
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    )
                    seeded = True

            final_count = int(
                conn.execute("SELECT COUNT(*) FROM energy_records").fetchone()[0]
            )
    return {"db_path": str(resolved_db), "record_count": final_count, "seeded": seeded}


def replace_energy_records(
    df: pd.DataFrame,
    filename: str,
    is_synthetic: bool,
    dataset_label: str,
    db_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Atomically replace energy_records and log upload metadata in SQLite."""
    resolved_db = db_path or settings.sqlite_db_path
    resolved_cfg = config_path or settings.buildings_config_path

    clean = df.copy()
    clean["timestamp"] = pd.to_datetime(clean["timestamp"]).dt.strftime("%Y-%m-%d")
    clean = clean.drop_duplicates(subset=["building_id", "timestamp"], keep="last")

    records = [
        (
            str(row["building_id"]),
            str(row["timestamp"]),
            str(row["building_name"]),
            float(row["energy_consumption_kwh"]),
        )
        for _, row in clean.iterrows()
    ]
    now_utc = datetime.now(timezone.utc).isoformat()

    with get_db_connection(resolved_db) as conn:
        with conn:
            _create_schema(conn)
            _sync_buildings_table(conn, resolved_cfg)
            conn.execute("DELETE FROM energy_records")
            conn.executemany(
                """
                INSERT OR REPLACE INTO energy_records (
                    building_id, timestamp, building_name, energy_consumption_kwh
                ) VALUES (?, ?, ?, ?)
                """,
                records,
            )
            conn.execute(
                """
                INSERT INTO dataset_uploads (
                    filename, is_synthetic, dataset_label, row_count,
                    building_count, date_start, date_end, uploaded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    int(is_synthetic),
                    dataset_label,
                    int(len(clean)),
                    int(clean["building_id"].nunique()),
                    str(clean["timestamp"].min()),
                    str(clean["timestamp"].max()),
                    now_utc,
                ),
            )

    return {
        "filename": filename,
        "is_synthetic": is_synthetic,
        "dataset_label": dataset_label,
        "row_count": int(len(clean)),
        "building_count": int(clean["building_id"].nunique()),
        "date_start": str(clean["timestamp"].min()),
        "date_end": str(clean["timestamp"].max()),
        "uploaded_at_utc": now_utc,
    }


def fetch_buildings(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all configured campus buildings from SQLite."""
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT building_id, building_name, category, floor_area_sqm,
                   base_load_kwh, alert_threshold_kwh, description
            FROM buildings
            ORDER BY building_id ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def fetch_all_records_df(db_path: Path | None = None) -> pd.DataFrame:
    """Load all energy records from SQLite into a sorted Pandas DataFrame."""
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT timestamp, building_id, building_name, energy_consumption_kwh
            FROM energy_records
            ORDER BY building_id ASC, timestamp ASC
            """
        ).fetchall()
    if not rows:
        return pd.DataFrame(
            columns=["timestamp", "building_id", "building_name", "energy_consumption_kwh"]
        )
    df = pd.DataFrame([dict(r) for r in rows])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    return df


def fetch_active_dataset_meta(db_path: Path | None = None) -> dict[str, Any]:
    """Return the latest dataset upload metadata from SQLite."""
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT filename, is_synthetic, dataset_label, row_count,
                   building_count, date_start, date_end, uploaded_at_utc
            FROM dataset_uploads
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        return {
            "filename": "none",
            "is_synthetic": True,
            "dataset_label": "No dataset loaded",
            "row_count": 0,
            "building_count": 0,
            "date_start": None,
            "date_end": None,
            "uploaded_at_utc": None,
        }
    data = dict(row)
    data["is_synthetic"] = bool(data["is_synthetic"])
    return data

