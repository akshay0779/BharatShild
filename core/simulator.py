"""Simulated IoT telemetry engine with slow drift, Gaussian noise, and fault injection."""

from __future__ import annotations

import math
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.auth import require_permission
from core.config import FAULT_PROFILES, SENSOR_KEYS
from core.database import (
    create_or_update_anomaly_event,
    get_asset_baselines,
    get_connection,
    get_equipment,
    get_recent_predictions,
    insert_prediction_and_update_asset,
    insert_sensor_reading,
    list_equipment,
    log_audit,
    prune_old_telemetry,
    set_equipment_fault,
    update_equipment_status,
)
from core.ml_models import evaluate_reading, load_models


class FleetSimulator:
    """Generates simulated sensor telemetry for the 5 fleet assets and runs ML inference."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        models_dir: str | Path | None = None,
        seed: int = 2026,
    ) -> None:
        self.db_path = db_path
        self.models_dir = models_dir
        self._lock = threading.RLock()
        self.rng = np.random.default_rng(seed)
        self._tick_count: int = 0
        self._drift_state: dict[str, dict[str, float]] = {}
        self._phase_offsets: dict[str, float] = {}
        self._anomaly_bundle, self._failure_bundle = load_models(models_dir=self.models_dir)

    def _next_reading_values(
        self,
        asset_id: str,
        fault_type: str,
        severity: float,
    ) -> dict[str, float]:
        baselines = get_asset_baselines(asset_id, db_path=self.db_path)
        drift_map = self._drift_state.setdefault(asset_id, {k: 0.0 for k in SENSOR_KEYS})
        phase_offset = self._phase_offsets.setdefault(asset_id, float(len(self._phase_offsets) * 1.1))
        phase = phase_offset + self._tick_count * 0.12
        reading: dict[str, float] = {}

        for idx, k in enumerate(SENSOR_KEYS):
            mean = float(baselines[k]["mean"])
            std = float(baselines[k]["std"])
            # Slow bounded random walk + gentle cyclic operating wave + Gaussian noise
            walk = drift_map[k]
            walk = 0.92 * walk + float(self.rng.normal(0.0, 0.12))
            walk = float(np.clip(walk, -1.2, 1.2))
            drift_map[k] = walk

            cyclic = 0.35 * math.sin(phase + idx * 0.7)
            noise = float(self.rng.normal(0.0, std))
            reading[k] = float(mean + (walk + cyclic) * std * 0.5 + noise)

        sev = float(np.clip(severity, 0.0, 1.0))
        if fault_type == "overheating" and sev > 0.0:
            reading["temperature"] += sev * 36.0 + float(self.rng.normal(0.0, 0.8))
            reading["current_load"] += sev * 14.0
            reading["pressure"] -= sev * 0.25
        elif fault_type == "high_vibration" and sev > 0.0:
            reading["vibration"] += sev * 5.4 + float(self.rng.normal(0.0, 0.2))
            reading["rpm"] += float(self.rng.normal(0.0, 40.0 * sev))
        elif fault_type == "pressure_drop" and sev > 0.0:
            reading["pressure"] -= sev * 2.9 + float(self.rng.normal(0.0, 0.08))
            reading["rpm"] -= sev * 125.0
            reading["temperature"] += sev * 4.5
        elif fault_type == "oil_leak" and sev > 0.0:
            reading["oil_level"] -= sev * 48.0 + float(self.rng.normal(0.0, 0.8))
            reading["pressure"] -= sev * 0.85
            reading["temperature"] += sev * 8.0
        elif fault_type == "bearing_wear" and sev > 0.0:
            reading["vibration"] += sev * 4.0 + float(self.rng.normal(0.0, 0.18))
            reading["temperature"] += sev * 18.5
            reading["current_load"] += sev * 16.5

        reading["oil_level"] = float(np.clip(reading["oil_level"], 2.0, 100.0))
        reading["pressure"] = float(max(0.2, reading["pressure"]))
        reading["vibration"] = float(max(0.05, reading["vibration"]))
        reading["rpm"] = float(max(0.0, reading["rpm"]))
        reading["current_load"] = float(max(0.0, reading["current_load"]))
        return reading

    def step_asset(
        self,
        asset_id: str,
        timestamp: str | None = None,
        persist_prediction: bool = True,
    ) -> dict[str, Any] | None:
        """Generate one simulated reading for an asset, run ML, and persist to SQLite."""
        with self._lock:
            eq = get_equipment(asset_id, db_path=self.db_path)
            if eq is None or eq["status"] == "offline":
                return None

            self._tick_count += 1
            fault_type = eq["active_fault"] or "none"
            severity = float(eq["fault_severity"] or 0.0)
            reading = self._next_reading_values(asset_id, fault_type, severity)

            reading_id = insert_sensor_reading(
                asset_id=asset_id,
                reading=reading,
                timestamp=timestamp,
                fault_type=fault_type,
                fault_severity=severity,
                is_simulated=True,
                db_path=self.db_path,
            )

            recent_preds = get_recent_predictions(asset_id=asset_id, limit=12, db_path=self.db_path)
            recent_risks = [float(p["failure_probability"]) for p in reversed(recent_preds)]

            ml_result = evaluate_reading(
                asset_id=asset_id,
                reading=reading,
                anomaly_bundle=self._anomaly_bundle,
                failure_bundle=self._failure_bundle,
                recent_risks=recent_risks,
                db_path=self.db_path,
            )

            alert_id = None
            if persist_prediction:
                insert_prediction_and_update_asset(
                    asset_id=asset_id,
                    prediction=ml_result,
                    timestamp=timestamp,
                    db_path=self.db_path,
                )
                if ml_result["is_anomalous"] or ml_result["risk_level"] in {"HIGH", "CRITICAL"}:
                    sev_label = ml_result["risk_level"]
                    if sev_label == "LOW":
                        sev_label = "MEDIUM"
                    event_fault = fault_type if fault_type != "none" else ml_result["inferred_fault"]
                    alert_id = create_or_update_anomaly_event(
                        asset_id=asset_id,
                        severity=sev_label,
                        fault_type=event_fault,
                        affected_sensors=ml_result["affected_sensors"]
                        or [c["sensor"] for c in ml_result["top_contributors"][:2]],
                        anomaly_score=ml_result["anomaly_score"],
                        explanation=ml_result["explanation"],
                        suggested_inspection=ml_result["suggested_inspection"],
                        timestamp=timestamp,
                        db_path=self.db_path,
                    )

            if self._tick_count % 120 == 0:
                prune_old_telemetry(keep_total=10000, db_path=self.db_path)

            return {
                "reading_id": reading_id,
                "asset_id": asset_id,
                "reading": reading,
                "ml": ml_result,
                "alert_id": alert_id,
            }

    def step_all(self, timestamp: str | None = None) -> list[dict[str, Any]]:
        """Advance simulation by one tick across all online/maintenance assets."""
        with self._lock:
            results = []
            for eq in list_equipment(db_path=self.db_path):
                if eq["status"] != "offline":
                    res = self.step_asset(eq["id"], timestamp=timestamp, persist_prediction=True)
                    if res is not None:
                        results.append(res)
            return results

    def seed_initial_history(self, points_per_asset: int = 24, step_seconds: int = 45) -> int:
        """Populate initial baseline history if sensor_readings is empty so charts work immediately."""
        with self._lock:
            with get_connection(self.db_path) as conn:
                count = conn.execute("SELECT COUNT(*) AS c FROM sensor_readings").fetchone()["c"]
                if count > 0:
                    return 0

                assets = [dict(r) for r in conn.execute("SELECT * FROM equipment ORDER BY id ASC").fetchall()]
                now = datetime.now(timezone.utc)
                start = now - timedelta(seconds=points_per_asset * step_seconds)
                rows_to_insert: list[tuple[Any, ...]] = []
                latest_readings: dict[str, tuple[dict[str, float], str]] = {}

                for i in range(points_per_asset):
                    ts = (start + timedelta(seconds=i * step_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    for eq in assets:
                        aid = eq["id"]
                        fault_type = eq["active_fault"] or "none"
                        severity = float(eq["fault_severity"] or 0.0)
                        reading = self._next_reading_values(aid, fault_type, severity)
                        rows_to_insert.append((
                            aid,
                            ts,
                            float(reading["temperature"]),
                            float(reading["vibration"]),
                            float(reading["pressure"]),
                            float(reading["oil_level"]),
                            float(reading["rpm"]),
                            float(reading["current_load"]),
                            1,
                            fault_type,
                            severity,
                        ))
                        latest_readings[aid] = (reading, ts)

                conn.executemany(
                    """
                    INSERT INTO sensor_readings (
                        asset_id, timestamp, temperature, vibration, pressure,
                        oil_level, rpm, current_load, is_simulated, fault_type, fault_severity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )

            for aid, (reading, ts) in latest_readings.items():
                ml_result = evaluate_reading(
                    asset_id=aid,
                    reading=reading,
                    anomaly_bundle=self._anomaly_bundle,
                    failure_bundle=self._failure_bundle,
                    recent_risks=None,
                    db_path=self.db_path,
                )
                insert_prediction_and_update_asset(
                    asset_id=aid,
                    prediction=ml_result,
                    timestamp=ts,
                    db_path=self.db_path,
                )
            return len(rows_to_insert)

    def seed_single_asset_history(self, asset_id: str, points: int = 18, step_seconds: int = 30) -> int:
        """Seed initial baseline history for a newly added machine."""
        with self._lock:
            now = datetime.now(timezone.utc)
            start = now - timedelta(seconds=points * step_seconds)
            rows_to_insert: list[tuple[Any, ...]] = []
            last_reading: dict[str, float] | None = None
            last_ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            for i in range(points):
                ts = (start + timedelta(seconds=i * step_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
                reading = self._next_reading_values(asset_id, "none", 0.0)
                rows_to_insert.append((
                    asset_id,
                    ts,
                    float(reading["temperature"]),
                    float(reading["vibration"]),
                    float(reading["pressure"]),
                    float(reading["oil_level"]),
                    float(reading["rpm"]),
                    float(reading["current_load"]),
                    1,
                    "none",
                    0.0,
                ))
                last_reading = reading
                last_ts = ts

            with get_connection(self.db_path) as conn:
                conn.executemany(
                    """
                    INSERT INTO sensor_readings (
                        asset_id, timestamp, temperature, vibration, pressure,
                        oil_level, rpm, current_load, is_simulated, fault_type, fault_severity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )

            if last_reading is not None:
                ml_result = evaluate_reading(
                    asset_id=asset_id,
                    reading=last_reading,
                    anomaly_bundle=self._anomaly_bundle,
                    failure_bundle=self._failure_bundle,
                    recent_risks=None,
                    db_path=self.db_path,
                )
                insert_prediction_and_update_asset(
                    asset_id=asset_id,
                    prediction=ml_result,
                    timestamp=last_ts,
                    db_path=self.db_path,
                )
            return len(rows_to_insert)


def inject_fault(
    acting_user: dict[str, Any] | None,
    asset_id: str,
    fault_type: str,
    severity: float,
    db_path: str | Path | None = None,
) -> None:
    """Inject a fault on an asset (RBAC enforced)."""
    require_permission(acting_user, "control_simulator")
    if fault_type not in FAULT_PROFILES:
        raise ValueError(f"Unknown fault type: {fault_type}")
    sev = float(np.clip(severity, 0.0, 1.0))
    if fault_type == "none":
        sev = 0.0
    set_equipment_fault(asset_id, fault_type, sev, db_path=db_path)
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="FAULT_INJECTED" if fault_type != "none" else "NORMAL_MODE_SET",
        target_type="equipment",
        target_id=asset_id,
        details=f"Fault={fault_type}, severity={sev:.2f}",
        db_path=db_path,
    )


def set_asset_operational_status(
    acting_user: dict[str, Any] | None,
    asset_id: str,
    status: str,
    db_path: str | Path | None = None,
) -> None:
    """Change equipment online/offline/maintenance status (RBAC enforced)."""
    require_permission(acting_user, "control_simulator")
    if status not in {"online", "offline", "maintenance"}:
        raise ValueError(f"Invalid operational status: {status}")
    update_equipment_status(asset_id, status, db_path=db_path)
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="ASSET_STATUS_CHANGED",
        target_type="equipment",
        target_id=asset_id,
        details=f"Status set to {status}",
        db_path=db_path,
    )
