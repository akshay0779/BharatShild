"""SQLite database layer for FLEETMIND AI."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import bcrypt

from core.config import ASSET_TYPE_SPECS, DEFAULT_DB_PATH, EQUIPMENT_BY_ID, EQUIPMENT_CATALOG


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the database path from explicit argument, environment, or default."""
    if db_path is not None:
        path = Path(db_path)
    elif os.environ.get("FLEETMIND_DB_PATH"):
        path = Path(os.environ["FLEETMIND_DB_PATH"])
    else:
        path = DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with foreign keys and busy timeout enabled."""
    resolved = get_db_path(db_path)
    conn = sqlite3.connect(str(resolved), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'manager', 'technician', 'viewer')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS equipment (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL,
    category TEXT NOT NULL,
    location TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'online' CHECK (status IN ('online', 'offline', 'maintenance')),
    operating_hours REAL NOT NULL DEFAULT 0.0,
    last_maintenance TEXT NOT NULL,
    health_score REAL NOT NULL DEFAULT 95.0,
    failure_risk REAL NOT NULL DEFAULT 0.05,
    risk_level TEXT NOT NULL DEFAULT 'LOW' CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    anomaly_score REAL NOT NULL DEFAULT 0.0,
    is_anomalous INTEGER NOT NULL DEFAULT 0,
    active_fault TEXT NOT NULL DEFAULT 'none',
    fault_severity REAL NOT NULL DEFAULT 0.0,
    last_reading_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sensor_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    temperature REAL NOT NULL,
    vibration REAL NOT NULL,
    pressure REAL NOT NULL,
    oil_level REAL NOT NULL,
    rpm REAL NOT NULL,
    current_load REAL NOT NULL,
    is_simulated INTEGER NOT NULL DEFAULT 1,
    fault_type TEXT NOT NULL DEFAULT 'none',
    fault_severity REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (asset_id) REFERENCES equipment(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    failure_probability REAL NOT NULL,
    risk_level TEXT NOT NULL CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    health_score REAL NOT NULL,
    rul_hours REAL NOT NULL,
    rul_uncertainty_hours REAL NOT NULL,
    top_contributors_json TEXT NOT NULL,
    model_version TEXT NOT NULL,
    is_synthetic_model INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (asset_id) REFERENCES equipment(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS anomaly_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    fault_type TEXT NOT NULL,
    affected_sensors_json TEXT NOT NULL,
    anomaly_score REAL NOT NULL,
    explanation TEXT NOT NULL,
    suggested_inspection TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'acknowledged', 'resolved')),
    resolved_at TEXT,
    resolved_by TEXT,
    FOREIGN KEY (asset_id) REFERENCES equipment(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS maintenance_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    alert_id INTEGER,
    priority TEXT NOT NULL CHECK (priority IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    assignee TEXT NOT NULL,
    due_date TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Open' CHECK (status IN ('Open', 'In Progress', 'Completed')),
    notes TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (asset_id) REFERENCES equipment(id) ON DELETE CASCADE,
    FOREIGN KEY (alert_id) REFERENCES anomaly_events(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS maintenance_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER,
    asset_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    performed_by TEXT NOT NULL,
    performed_at TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    operating_hours_at_service REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (task_id) REFERENCES maintenance_tasks(id) ON DELETE SET NULL,
    FOREIGN KEY (asset_id) REFERENCES equipment(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS spare_parts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    part_number TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL,
    quantity_in_stock INTEGER NOT NULL DEFAULT 0,
    reorder_level INTEGER NOT NULL DEFAULT 2,
    unit_cost REAL NOT NULL DEFAULT 0.0,
    location TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    username TEXT NOT NULL,
    role TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_sensor_readings_asset_ts
    ON sensor_readings(asset_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_sensor_readings_ts
    ON sensor_readings(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_asset_ts
    ON predictions(asset_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_ts
    ON predictions(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_anomaly_events_asset_ts
    ON anomaly_events(asset_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_anomaly_events_status
    ON anomaly_events(status, severity);
CREATE INDEX IF NOT EXISTS idx_maintenance_tasks_status
    ON maintenance_tasks(status);
CREATE INDEX IF NOT EXISTS idx_maintenance_tasks_asset_status
    ON maintenance_tasks(asset_id, status);
CREATE INDEX IF NOT EXISTS idx_maintenance_history_asset_ts
    ON maintenance_history(asset_id, performed_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_ts
    ON audit_logs(timestamp DESC);
"""

DEMO_USERS = [
    ("admin", "admin123", "Alex Mercer (Fleet Admin)", "admin"),
    ("manager", "manager123", "Morgan Vance (Operations Manager)", "manager"),
    ("tech", "tech123", "Riley Chen (Field Technician)", "technician"),
    ("viewer", "viewer123", "Samira Patel (Observer)", "viewer"),
]

INITIAL_SPARE_PARTS = [
    ("SP-GEN-101", "Radiator Cooling Fan Assembly", "generator", 4, 2, 420.0, "Warehouse A-03"),
    ("SP-GEN-102", "Alternator Bearing Kit SKF-6308", "generator", 6, 3, 185.0, "Warehouse A-04"),
    ("SP-PUMP-201", "Mechanical Shaft Seal Kit", "pump", 5, 2, 240.0, "Warehouse B-01"),
    ("SP-COMP-301", "Air/Oil Separator Cartridge", "compressor", 3, 2, 310.0, "Warehouse C-02"),
    ("SP-ENG-401", "Heavy-Duty Oil Sump Gasket Set", "vehicle_engine", 7, 3, 95.0, "Warehouse D-01"),
]


def _hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def init_db(db_path: str | Path | None = None) -> Path:
    """Create schema, seed demo users, equipment, spare parts, and initial maintenance history."""
    resolved = get_db_path(db_path)
    now_iso = utc_now_iso()

    with get_connection(resolved) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(SCHEMA_SQL)
        # Safe migration for existing DBs: add baselines_json if missing
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(equipment)").fetchall()}
        if "baselines_json" not in cols:
            conn.execute("ALTER TABLE equipment ADD COLUMN baselines_json TEXT;")

        for username, password, full_name, role in DEMO_USERS:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO users (username, password_hash, full_name, role, is_active, created_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    """,
                    (username, _hash_password(password), full_name, role, now_iso),
                )

        for asset in EQUIPMENT_CATALOG:
            existing = conn.execute(
                "SELECT id FROM equipment WHERE id = ?", (asset["id"],)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO equipment (
                        id, name, asset_type, category, location, status,
                        operating_hours, last_maintenance, health_score, failure_risk,
                        risk_level, anomaly_score, is_anomalous, active_fault,
                        fault_severity, last_reading_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'online', ?, ?, 96.0, 0.04, 'LOW', 0.05, 0, 'none', 0.0, ?, ?)
                    """,
                    (
                        asset["id"],
                        asset["name"],
                        asset["asset_type"],
                        asset["category"],
                        asset["location"],
                        asset["operating_hours"],
                        asset["last_maintenance"],
                        now_iso,
                        now_iso,
                    ),
                )

        for part_num, name, asset_type, qty, reorder, cost, loc in INITIAL_SPARE_PARTS:
            existing = conn.execute(
                "SELECT id FROM spare_parts WHERE part_number = ?", (part_num,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO spare_parts (
                        part_number, name, asset_type, quantity_in_stock,
                        reorder_level, unit_cost, location
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (part_num, name, asset_type, qty, reorder, cost, loc),
                )

        hist_count = conn.execute("SELECT COUNT(*) AS c FROM maintenance_history").fetchone()["c"]
        if hist_count == 0:
            base_dt = datetime.now(timezone.utc) - timedelta(days=14)
            initial_logs = [
                ("GEN-001", "Scheduled PM-2 Service", "tech", (base_dt + timedelta(days=2)).strftime("%Y-%m-%dT09:30:00Z"),
                 "Replaced coolant filter and verified alternator insulation resistance.", 1390.0),
                ("GEN-002", "Oil & Filter Change", "tech", (base_dt + timedelta(days=5)).strftime("%Y-%m-%dT11:15:00Z"),
                 "15W-40 synthetic oil refill; oil pressure nominal.", 960.0),
                ("PUMP-001", "Seal & Alignment Check", "tech", (base_dt + timedelta(days=1)).strftime("%Y-%m-%dT14:00:00Z"),
                 "Laser shaft alignment verified within 0.03 mm tolerance.", 2095.0),
                ("COMP-001", "Intake Valve Inspection", "manager", (base_dt + timedelta(days=7)).strftime("%Y-%m-%dT10:00:00Z"),
                 "Cleaned intake pre-filter and inspected air receiver relief valve.", 1740.0),
                ("ENG-001", "Diagnostics & Belt Check", "tech", (base_dt + timedelta(days=10)).strftime("%Y-%m-%dT16:20:00Z"),
                 "Verified serpentine belt tension and turbo boost hose clamps.", 625.0),
            ]
            for asset_id, action_type, performer, ts, notes, hrs in initial_logs:
                conn.execute(
                    """
                    INSERT INTO maintenance_history (
                        task_id, asset_id, action_type, performed_by,
                        performed_at, notes, operating_hours_at_service
                    ) VALUES (NULL, ?, ?, ?, ?, ?, ?)
                    """,
                    (asset_id, action_type, performer, ts, notes, hrs),
                )

    return resolved


def log_audit(
    username: str,
    role: str,
    action: str,
    target_type: str,
    target_id: str,
    details: str = "",
    db_path: str | Path | None = None,
) -> None:
    """Write an immutable audit log entry."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (timestamp, username, role, action, target_type, target_id, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (utc_now_iso(), username, role, action, target_type, str(target_id), details),
        )


def list_equipment(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all equipment records ordered by ID."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM equipment ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def get_equipment(asset_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return a single equipment record by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM equipment WHERE id = ?", (asset_id,)).fetchone()
        return dict(row) if row else None


def get_asset_baselines(asset_id: str, db_path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """Resolve sensor baselines for any built-in or dynamically added asset."""
    if asset_id in EQUIPMENT_BY_ID:
        return EQUIPMENT_BY_ID[asset_id]["baselines"]
    eq = get_equipment(asset_id, db_path=db_path)
    if eq is not None:
        raw_json = eq.get("baselines_json")
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict) and parsed:
                    return parsed
            except json.JSONDecodeError:
                pass
        asset_type = eq.get("asset_type", "generator")
        if asset_type in ASSET_TYPE_SPECS:
            return ASSET_TYPE_SPECS[asset_type]["baselines"]
    return ASSET_TYPE_SPECS["generator"]["baselines"]


def insert_equipment_row(
    asset_id: str,
    name: str,
    asset_type: str,
    category: str,
    location: str,
    operating_hours: float = 0.0,
    last_maintenance: str | None = None,
    baselines: dict[str, dict[str, float]] | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Insert a new equipment asset into SQLite."""
    now_iso = utc_now_iso()
    maint_date = last_maintenance or now_iso[:10]
    chosen_baselines = baselines or ASSET_TYPE_SPECS.get(asset_type, ASSET_TYPE_SPECS["generator"])["baselines"]
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO equipment (
                id, name, asset_type, category, location, status,
                operating_hours, last_maintenance, health_score, failure_risk,
                risk_level, anomaly_score, is_anomalous, active_fault,
                fault_severity, last_reading_at, created_at, baselines_json
            ) VALUES (?, ?, ?, ?, ?, 'online', ?, ?, 96.0, 0.04, 'LOW', 0.05, 0, 'none', 0.0, ?, ?, ?)
            """,
            (
                asset_id,
                name,
                asset_type,
                category,
                location,
                float(operating_hours),
                maint_date,
                now_iso,
                now_iso,
                json.dumps(chosen_baselines),
            ),
        )


def delete_equipment_row(asset_id: str, db_path: str | Path | None = None) -> None:
    """Remove an equipment asset and cascading telemetry/tasks from SQLite."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM equipment WHERE id = ?", (asset_id,))


def update_equipment_status(
    asset_id: str,
    status: str,
    db_path: str | Path | None = None,
) -> None:
    """Update operational status ('online', 'offline', 'maintenance') for an asset."""
    with get_connection(db_path) as conn:
        conn.execute("UPDATE equipment SET status = ? WHERE id = ?", (status, asset_id))


def set_equipment_fault(
    asset_id: str,
    fault_type: str,
    severity: float,
    db_path: str | Path | None = None,
) -> None:
    """Update active fault and severity for an asset."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE equipment SET active_fault = ?, fault_severity = ? WHERE id = ?",
            (fault_type, float(severity), asset_id),
        )


def insert_sensor_reading(
    asset_id: str,
    reading: dict[str, float],
    timestamp: str | None = None,
    fault_type: str = "none",
    fault_severity: float = 0.0,
    is_simulated: bool = True,
    db_path: str | Path | None = None,
) -> int:
    """Insert a simulated sensor reading and return its row ID."""
    ts = timestamp or utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO sensor_readings (
                asset_id, timestamp, temperature, vibration, pressure,
                oil_level, rpm, current_load, is_simulated, fault_type, fault_severity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asset_id,
                ts,
                float(reading["temperature"]),
                float(reading["vibration"]),
                float(reading["pressure"]),
                float(reading["oil_level"]),
                float(reading["rpm"]),
                float(reading["current_load"]),
                1 if is_simulated else 0,
                fault_type,
                float(fault_severity),
            ),
        )
        conn.execute(
            "UPDATE equipment SET last_reading_at = ?, operating_hours = operating_hours + 0.0005 WHERE id = ?",
            (ts, asset_id),
        )
        return int(cur.lastrowid)


def insert_prediction_and_update_asset(
    asset_id: str,
    prediction: dict[str, Any],
    timestamp: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Persist an ML prediction and synchronize current health/risk fields on equipment."""
    ts = timestamp or utc_now_iso()
    contributors_json = json.dumps(prediction.get("top_contributors", []))
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                asset_id, timestamp, failure_probability, risk_level,
                health_score, rul_hours, rul_uncertainty_hours,
                top_contributors_json, model_version, is_synthetic_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                asset_id,
                ts,
                float(prediction["failure_probability"]),
                prediction["risk_level"],
                float(prediction["health_score"]),
                float(prediction["rul_hours"]),
                float(prediction["rul_uncertainty_hours"]),
                contributors_json,
                prediction["model_version"],
            ),
        )
        conn.execute(
            """
            UPDATE equipment
            SET health_score = ?,
                failure_risk = ?,
                risk_level = ?,
                anomaly_score = ?,
                is_anomalous = ?,
                last_reading_at = COALESCE(last_reading_at, ?)
            WHERE id = ?
            """,
            (
                float(prediction["health_score"]),
                float(prediction["failure_probability"]),
                prediction["risk_level"],
                float(prediction["anomaly_score"]),
                1 if prediction["is_anomalous"] else 0,
                ts,
                asset_id,
            ),
        )
        return int(cur.lastrowid)


def create_or_update_anomaly_event(
    asset_id: str,
    severity: str,
    fault_type: str,
    affected_sensors: list[str],
    anomaly_score: float,
    explanation: str,
    suggested_inspection: str,
    timestamp: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Create a new alert or update an active open alert for the same asset/fault within a short window."""
    ts = timestamp or utc_now_iso()
    sensors_json = json.dumps(affected_sensors)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            """
            SELECT id, severity FROM anomaly_events
            WHERE asset_id = ? AND fault_type = ? AND status IN ('open', 'acknowledged')
            ORDER BY id DESC LIMIT 1
            """,
            (asset_id, fault_type),
        ).fetchone()
        if existing is not None:
            severity_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
            chosen_sev = (
                severity
                if severity_rank.get(severity, 0) >= severity_rank.get(existing["severity"], 0)
                else existing["severity"]
            )
            conn.execute(
                """
                UPDATE anomaly_events
                SET timestamp = ?, severity = ?, affected_sensors_json = ?,
                    anomaly_score = ?, explanation = ?, suggested_inspection = ?
                WHERE id = ?
                """,
                (ts, chosen_sev, sensors_json, float(anomaly_score), explanation, suggested_inspection, existing["id"]),
            )
            return int(existing["id"])

        cur = conn.execute(
            """
            INSERT INTO anomaly_events (
                asset_id, timestamp, severity, fault_type,
                affected_sensors_json, anomaly_score, explanation,
                suggested_inspection, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open')
            """,
            (
                asset_id,
                ts,
                severity,
                fault_type,
                sensors_json,
                float(anomaly_score),
                explanation,
                suggested_inspection,
            ),
        )
        return int(cur.lastrowid)


def get_recent_readings(
    asset_id: str,
    minutes: int | None = None,
    limit: int = 300,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch recent sensor readings for an asset ordered chronologically (oldest -> newest)."""
    with get_connection(db_path) as conn:
        if minutes is not None and minutes > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows = conn.execute(
                """
                SELECT * FROM sensor_readings
                WHERE asset_id = ? AND timestamp >= ?
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (asset_id, cutoff, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM sensor_readings
                WHERE asset_id = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (asset_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]


def get_latest_reading(asset_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return the latest sensor reading for a given asset."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM sensor_readings WHERE asset_id = ? ORDER BY timestamp DESC, id DESC LIMIT 1",
            (asset_id,),
        ).fetchone()
        return dict(row) if row else None


def get_recent_predictions(
    asset_id: str | None = None,
    limit: int = 50,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch recent AI predictions."""
    with get_connection(db_path) as conn:
        if asset_id:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE asset_id = ? ORDER BY timestamp DESC, id DESC LIMIT ?",
                (asset_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY timestamp DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            try:
                d["top_contributors"] = json.loads(d.get("top_contributors_json") or "[]")
            except json.JSONDecodeError:
                d["top_contributors"] = []
            result.append(d)
        return result


def get_alerts(
    status_filter: str | None = None,
    severity_filter: str | None = None,
    asset_id: str | None = None,
    limit: int = 200,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch anomaly events / alerts with optional filters."""
    clauses: list[str] = []
    params: list[Any] = []
    if status_filter:
        clauses.append("status = ?")
        params.append(status_filter)
    if severity_filter:
        clauses.append("severity = ?")
        params.append(severity_filter)
    if asset_id:
        clauses.append("asset_id = ?")
        params.append(asset_id)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM anomaly_events {where_sql} ORDER BY timestamp DESC, id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            try:
                d["affected_sensors"] = json.loads(d.get("affected_sensors_json") or "[]")
            except json.JSONDecodeError:
                d["affected_sensors"] = []
            result.append(d)
        return result


def get_maintenance_tasks(
    status_filter: str | None = None,
    asset_id: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch maintenance tasks."""
    clauses: list[str] = []
    params: list[Any] = []
    if status_filter:
        clauses.append("status = ?")
        params.append(status_filter)
    if asset_id:
        clauses.append("asset_id = ?")
        params.append(asset_id)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM maintenance_tasks {where_sql} ORDER BY created_at DESC, id DESC",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]


def get_maintenance_history(
    asset_id: str | None = None,
    limit: int = 100,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch maintenance history entries."""
    with get_connection(db_path) as conn:
        if asset_id:
            rows = conn.execute(
                "SELECT * FROM maintenance_history WHERE asset_id = ? ORDER BY performed_at DESC, id DESC LIMIT ?",
                (asset_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM maintenance_history ORDER BY performed_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_spare_parts(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Fetch spare parts catalog."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM spare_parts ORDER BY part_number ASC").fetchall()
        return [dict(r) for r in rows]


def get_audit_logs(limit: int = 100, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Fetch recent audit logs."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY timestamp DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_fleet_kpis(db_path: str | Path | None = None) -> dict[str, Any]:
    """Compute real-time fleet KPIs directly from SQLite tables."""
    with get_connection(db_path) as conn:
        eq_rows = conn.execute("SELECT * FROM equipment").fetchall()
        total_assets = len(eq_rows)
        online_assets = sum(1 for r in eq_rows if r["status"] == "online")
        avg_health = (
            sum(float(r["health_score"]) for r in eq_rows) / total_assets
            if total_assets > 0
            else 0.0
        )
        # Readiness factors online ratio, health score, and absence of critical risks
        critical_count = sum(1 for r in eq_rows if r["risk_level"] == "CRITICAL")
        readiness = 0.0
        if total_assets > 0:
            availability_pct = (online_assets / total_assets) * 100.0
            readiness = max(0.0, min(100.0, 0.55 * avg_health + 0.45 * availability_pct - 6.0 * critical_count))

        active_alerts = conn.execute(
            "SELECT COUNT(*) AS c FROM anomaly_events WHERE status IN ('open', 'acknowledged')"
        ).fetchone()["c"]
        critical_alerts = conn.execute(
            "SELECT COUNT(*) AS c FROM anomaly_events WHERE status IN ('open', 'acknowledged') AND severity = 'CRITICAL'"
        ).fetchone()["c"]
        open_tasks = conn.execute(
            "SELECT COUNT(*) AS c FROM maintenance_tasks WHERE status IN ('Open', 'In Progress')"
        ).fetchone()["c"]
        completed_tasks = conn.execute(
            "SELECT COUNT(*) AS c FROM maintenance_tasks WHERE status = 'Completed'"
        ).fetchone()["c"]

        return {
            "total_assets": total_assets,
            "online_assets": online_assets,
            "active_alerts": int(active_alerts),
            "critical_alerts": int(critical_alerts),
            "avg_fleet_health": round(avg_health, 1),
            "readiness_pct": round(readiness, 1),
            "open_tasks": int(open_tasks),
            "completed_tasks": int(completed_tasks),
        }


def prune_old_telemetry(keep_total: int = 10000, db_path: str | Path | None = None) -> None:
    """Trim oldest sensor readings and predictions beyond retention cap to keep SQLite fast."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            DELETE FROM sensor_readings
            WHERE id NOT IN (
                SELECT id FROM sensor_readings ORDER BY id DESC LIMIT ?
            )
            """,
            (keep_total,),
        )
        conn.execute(
            """
            DELETE FROM predictions
            WHERE id NOT IN (
                SELECT id FROM predictions ORDER BY id DESC LIMIT ?
            )
            """,
            (keep_total,),
        )
