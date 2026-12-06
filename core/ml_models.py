"""Machine learning pipeline: Isolation Forest anomaly detection, Random Forest failure risk, and experimental RUL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.config import (
    EQUIPMENT_BY_ID,
    EQUIPMENT_CATALOG,
    FAULT_PROFILES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SENSOR_KEYS,
    SENSOR_META,
)
from core.database import get_asset_baselines

MODEL_VERSION = "rf-if-v1.0-synthetic"
SYNTHETIC_DISCLAIMER = (
    "Model trained and evaluated exclusively on synthetic physics-inspired telemetry. "
    "Reported precision, recall, F1, and RUL are research demonstration metrics and are NOT "
    "validated on real-world industrial or military equipment."
)


def compute_normalized_deviations(
    asset_id: str,
    reading: dict[str, float],
    db_path: str | Path | None = None,
) -> dict[str, float]:
    """Compute signed z-score deviations relative to the asset's normal operating baseline."""
    baselines = get_asset_baselines(asset_id, db_path=db_path)
    deviations: dict[str, float] = {}
    for key in SENSOR_KEYS:
        base = baselines[key]
        val = float(reading[key])
        deviations[key] = (val - float(base["mean"])) / max(float(base["std"]), 1e-6)
    return deviations


def _reading_to_feature_vector(asset_id: str, reading: dict[str, float]) -> np.ndarray:
    devs = compute_normalized_deviations(asset_id, reading)
    return np.array([devs[k] for k in SENSOR_KEYS], dtype=float)


def _apply_synthetic_fault(
    rng: np.random.Generator,
    asset_id: str,
    fault_type: str,
    severity: float,
) -> dict[str, float]:
    """Generate a single synthetic reading for training/testing without sharing runtime simulator state."""
    baselines = EQUIPMENT_BY_ID[asset_id]["baselines"]
    reading: dict[str, float] = {}
    drift = rng.normal(0.0, 0.45)
    for k in SENSOR_KEYS:
        mean = float(baselines[k]["mean"])
        std = float(baselines[k]["std"])
        reading[k] = float(mean + drift * std * 0.5 + rng.normal(0.0, std))

    if fault_type == "overheating":
        reading["temperature"] += severity * 34.0 + rng.normal(0.0, 1.5)
        reading["current_load"] += severity * 14.0
        reading["pressure"] -= severity * 0.25
    elif fault_type == "high_vibration":
        reading["vibration"] += severity * 5.2 + rng.normal(0.0, 0.3)
        reading["rpm"] += rng.normal(0.0, 45.0 * severity)
    elif fault_type == "pressure_drop":
        reading["pressure"] -= severity * 2.8 + rng.normal(0.0, 0.12)
        reading["rpm"] -= severity * 120.0
        reading["temperature"] += severity * 4.5
    elif fault_type == "oil_leak":
        reading["oil_level"] -= severity * 46.0 + rng.normal(0.0, 1.5)
        reading["pressure"] -= severity * 0.85
        reading["temperature"] += severity * 8.0
    elif fault_type == "bearing_wear":
        reading["vibration"] += severity * 3.8 + rng.normal(0.0, 0.25)
        reading["temperature"] += severity * 18.0
        reading["current_load"] += severity * 16.0

    # Clamp physical bounds
    reading["oil_level"] = float(np.clip(reading["oil_level"], 0.0, 100.0))
    reading["pressure"] = float(max(0.1, reading["pressure"]))
    reading["vibration"] = float(max(0.05, reading["vibration"]))
    reading["rpm"] = float(max(0.0, reading["rpm"]))
    reading["current_load"] = float(max(0.0, reading["current_load"]))
    return reading


def generate_synthetic_dataset(
    n_samples: int = 5000,
    seed: int = 42,
    save_csv: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate balanced synthetic normal and fault telemetry across all 5 assets."""
    rng = np.random.default_rng(seed)
    asset_ids = [a["id"] for a in EQUIPMENT_CATALOG]
    fault_types = ["overheating", "high_vibration", "pressure_drop", "oil_leak", "bearing_wear"]

    rows: list[dict[str, Any]] = []
    features: list[np.ndarray] = []
    labels: list[int] = []

    n_normal = n_samples // 2
    n_fault = n_samples - n_normal

    for _ in range(n_normal):
        asset_id = asset_ids[int(rng.integers(0, len(asset_ids)))]
        reading = _apply_synthetic_fault(rng, asset_id, "none", 0.0)
        vec = _reading_to_feature_vector(asset_id, reading)
        rows.append({"asset_id": asset_id, "fault_type": "none", "label": 0, **reading})
        features.append(vec)
        labels.append(0)

    for i in range(n_fault):
        asset_id = asset_ids[int(rng.integers(0, len(asset_ids)))]
        fault_type = fault_types[i % len(fault_types)]
        # Include moderate and borderline severities (0.22 to 1.0) for realistic evaluation
        severity = float(rng.uniform(0.22, 1.0))
        reading = _apply_synthetic_fault(rng, asset_id, fault_type, severity)
        vec = _reading_to_feature_vector(asset_id, reading)
        rows.append({"asset_id": asset_id, "fault_type": fault_type, "label": 1, **reading})
        features.append(vec)
        labels.append(1)

    df_raw = pd.DataFrame(rows)
    X = np.vstack(features)
    y = np.array(labels, dtype=int)

    if save_csv:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        df_raw.to_csv(RAW_DATA_DIR / "synthetic_telemetry.csv", index=False)
        df_proc = pd.DataFrame(X, columns=[f"z_{k}" for k in SENSOR_KEYS])
        df_proc["asset_id"] = df_raw["asset_id"]
        df_proc["fault_type"] = df_raw["fault_type"]
        df_proc["label"] = y
        df_proc.to_csv(PROCESSED_DATA_DIR / "training_features.csv", index=False)

    return df_raw, X, y


def train_and_save_models(
    models_dir: str | Path | None = None,
    seed: int = 42,
    save_csv: bool = True,
) -> dict[str, Any]:
    """Train IsolationForest & RandomForest with proper train/test split and no data leakage."""
    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    _, X, y = generate_synthetic_dataset(n_samples=5000, seed=seed, save_csv=save_csv)

    # Strict train/test split BEFORE fitting scalers or models (prevents data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    # 1. Anomaly detector: Isolation Forest trained ONLY on normal training samples
    X_train_normal = X_train[y_train == 0]
    if_scaler = StandardScaler()
    X_train_normal_scaled = if_scaler.fit_transform(X_train_normal)

    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.025,
        random_state=seed,
    )
    iso_forest.fit(X_train_normal_scaled)

    # Evaluate Isolation Forest on held-out test set
    X_test_if_scaled = if_scaler.transform(X_test)
    if_test_raw = iso_forest.predict(X_test_if_scaled)  # 1 normal, -1 anomaly
    if_test_pred = np.where(if_test_raw == -1, 1, 0)
    if_metrics = {
        "precision": round(float(precision_score(y_test, if_test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, if_test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, if_test_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, if_test_pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, if_test_pred).tolist(),
    }

    # 2. Failure Risk classifier: Random Forest fitted on X_train only
    rf_scaler = StandardScaler()
    X_train_rf_scaled = rf_scaler.fit_transform(X_train)
    X_test_rf_scaled = rf_scaler.transform(X_test)

    rf_clf = RandomForestClassifier(
        n_estimators=180,
        max_depth=10,
        min_samples_leaf=3,
        random_state=seed,
        class_weight="balanced",
    )
    rf_clf.fit(X_train_rf_scaled, y_train)

    rf_test_pred = rf_clf.predict(X_test_rf_scaled)
    rf_cm = confusion_matrix(y_test, rf_test_pred).tolist()
    rf_metrics = {
        "precision": round(float(precision_score(y_test, rf_test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, rf_test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, rf_test_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, rf_test_pred)), 4),
        "confusion_matrix": rf_cm,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "feature_importances": {
            SENSOR_KEYS[idx]: round(float(imp), 4)
            for idx, imp in enumerate(rf_clf.feature_importances_)
        },
    }

    metadata = {
        "model_version": MODEL_VERSION,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "feature_names": SENSOR_KEYS,
        "isolation_forest_metrics": if_metrics,
        "random_forest_metrics": rf_metrics,
    }

    anomaly_bundle = {
        "model": iso_forest,
        "scaler": if_scaler,
        "feature_names": SENSOR_KEYS,
        "model_version": MODEL_VERSION,
        "metrics": if_metrics,
        "disclaimer": SYNTHETIC_DISCLAIMER,
    }
    failure_bundle = {
        "model": rf_clf,
        "scaler": rf_scaler,
        "feature_names": SENSOR_KEYS,
        "model_version": MODEL_VERSION,
        "metrics": rf_metrics,
        "disclaimer": SYNTHETIC_DISCLAIMER,
    }

    joblib.dump(anomaly_bundle, target_dir / "anomaly_model.joblib")
    joblib.dump(failure_bundle, target_dir / "failure_model.joblib")
    with open(target_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def load_models(models_dir: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load joblib model bundles, training them automatically if missing."""
    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    anomaly_path = target_dir / "anomaly_model.joblib"
    failure_path = target_dir / "failure_model.joblib"
    if not anomaly_path.exists() or not failure_path.exists():
        train_and_save_models(models_dir=target_dir)
    anomaly_bundle = joblib.load(anomaly_path)
    failure_bundle = joblib.load(failure_path)
    return anomaly_bundle, failure_bundle


def get_model_metrics(models_dir: str | Path | None = None) -> dict[str, Any]:
    """Return stored evaluation metrics and synthetic disclaimer."""
    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    meta_path = target_dir / "model_metadata.json"
    if not meta_path.exists():
        return train_and_save_models(models_dir=target_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def classify_risk_level(failure_probability: float) -> str:
    """Map continuous failure probability [0, 1] to discrete risk tiers."""
    if failure_probability >= 0.80:
        return "CRITICAL"
    if failure_probability >= 0.55:
        return "HIGH"
    if failure_probability >= 0.25:
        return "MEDIUM"
    return "LOW"


def _infer_fault_signature(deviations: dict[str, float]) -> str:
    """Infer plain-language fault signature from sensor z-score pattern."""
    temp_z = deviations["temperature"]
    vib_z = deviations["vibration"]
    press_z = deviations["pressure"]
    oil_z = deviations["oil_level"]
    load_z = deviations["current_load"]

    if oil_z < -4.0:
        return "oil_leak"
    if temp_z > 4.0 and vib_z < 3.0:
        return "overheating"
    if vib_z > 3.5 and temp_z > 3.0 and load_z > 2.0:
        return "bearing_wear"
    if vib_z > 3.5:
        return "high_vibration"
    if press_z < -3.5:
        return "pressure_drop"
    return "multi_sensor_drift"


def estimate_experimental_rul(
    failure_probability: float,
    health_score: float,
    recent_risks: list[float] | None = None,
) -> tuple[float, float, str]:
    """
    Experimental Remaining Useful Life (RUL) estimator from risk level & short-term risk slope.
    Returns (rul_hours, uncertainty_hours, limitations_note).
    """
    slope = 0.0
    if recent_risks and len(recent_risks) >= 3:
        y_vals = np.array(recent_risks[-12:], dtype=float)
        x_vals = np.arange(len(y_vals), dtype=float)
        if np.std(x_vals) > 0:
            slope = float(np.polyfit(x_vals, y_vals, 1)[0])

    # Base nominal horizon ~1200h at zero risk, decaying exponentially as risk rises
    base_rul = max(2.0, 1200.0 * ((1.0 - min(0.985, failure_probability)) ** 2.2) * (health_score / 100.0))
    if slope > 0.005:
        acceleration = 1.0 + min(3.0, slope * 40.0)
        base_rul = max(1.5, base_rul / acceleration)

    uncertainty = max(1.5, base_rul * (0.18 + 0.22 * failure_probability))
    note = (
        "Experimental heuristic RUL derived from synthetic failure probability and short-window risk slope. "
        "Wide confidence interval; not calibrated against physical run-to-failure survival curves."
    )
    return round(float(base_rul), 1), round(float(uncertainty), 1), note


def evaluate_reading(
    asset_id: str,
    reading: dict[str, float],
    anomaly_bundle: dict[str, Any],
    failure_bundle: dict[str, Any],
    recent_risks: list[float] | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Isolation Forest + Random Forest + Experimental RUL on a single asset reading."""
    deviations = compute_normalized_deviations(asset_id, reading, db_path=db_path)
    baselines = get_asset_baselines(asset_id, db_path=db_path)
    vec = np.array([[deviations[k] for k in SENSOR_KEYS]], dtype=float)

    # Anomaly detection
    if_scaled = anomaly_bundle["scaler"].transform(vec)
    iso_forest: IsolationForest = anomaly_bundle["model"]
    raw_decision = float(iso_forest.decision_function(if_scaled)[0])
    if_pred = int(iso_forest.predict(if_scaled)[0])
    anomaly_score = float(np.clip(0.5 - raw_decision * 2.0, 0.0, 1.0))

    # Affected sensors: |z| >= 2.5
    affected = [
        k for k in sorted(SENSOR_KEYS, key=lambda s: abs(deviations[s]), reverse=True)
        if abs(deviations[k]) >= 2.5
    ]
    is_anomalous = bool(if_pred == -1 or anomaly_score >= 0.55 or len(affected) >= 1 and max(abs(deviations[k]) for k in affected) >= 3.2)

    # Failure risk prediction
    rf_scaled = failure_bundle["scaler"].transform(vec)
    rf_clf: RandomForestClassifier = failure_bundle["model"]
    proba = float(rf_clf.predict_proba(rf_scaled)[0][1])
    risk_level = classify_risk_level(proba)

    # Health score combines low failure risk and low anomaly score
    max_abs_z = max(abs(v) for v in deviations.values())
    penalty = 68.0 * proba + 18.0 * anomaly_score + min(14.0, max(0.0, (max_abs_z - 2.0) * 2.2))
    health_score = round(float(np.clip(100.0 - penalty, 4.0, 99.5)), 1)

    # Top contributing sensors (blend RF global importance with local |z|)
    importances = rf_clf.feature_importances_
    contrib_scores = []
    for idx, k in enumerate(SENSOR_KEYS):
        z = deviations[k]
        local_weight = abs(z) * (0.4 + float(importances[idx]))
        meta = SENSOR_META[k]
        base_mean = float(baselines[k]["mean"])
        val = float(reading[k])
        contrib_scores.append(
            {
                "sensor": k,
                "label": meta["label"],
                "unit": meta["unit"],
                "value": round(val, meta["decimals"]),
                "baseline_mean": base_mean,
                "z_score": round(z, 2),
                "contribution": round(local_weight, 3),
                "direction": "above baseline" if z >= 0 else "below baseline",
            }
        )
    contrib_scores.sort(key=lambda c: c["contribution"], reverse=True)
    top_contributors = contrib_scores[:3]

    # Plain-language explanation
    if is_anomalous or proba >= 0.35:
        sig = _infer_fault_signature(deviations)
        sig_label = FAULT_PROFILES.get(sig, {}).get("label", "Multi-Sensor Drift")
        parts = []
        for c in top_contributors:
            if abs(c["z_score"]) >= 2.0:
                parts.append(
                    f"{c['label']} is {c['value']} {c['unit']} "
                    f"({c['z_score']:+.1f}σ vs {c['baseline_mean']} {c['unit']} baseline)"
                )
        detail_str = "; ".join(parts) if parts else "subtle multivariate deviation detected"
        explanation = f"{sig_label} signature detected on {asset_id}: {detail_str}."
        suggested = FAULT_PROFILES.get(sig, {}).get(
            "suggested_inspection",
            "Inspect highlighted subsystem, verify sensor calibration, and review load profile.",
        )
    else:
        sig = "none"
        explanation = f"All 6 telemetry channels on {asset_id} are operating within nominal baseline bounds."
        suggested = FAULT_PROFILES["none"]["suggested_inspection"]

    rul_hours, rul_unc, rul_note = estimate_experimental_rul(proba, health_score, recent_risks)

    return {
        "anomaly_score": round(anomaly_score, 3),
        "raw_if_decision": round(raw_decision, 4),
        "is_anomalous": is_anomalous,
        "affected_sensors": affected,
        "inferred_fault": sig,
        "explanation": explanation,
        "suggested_inspection": suggested,
        "failure_probability": round(proba, 3),
        "risk_level": risk_level,
        "health_score": health_score,
        "rul_hours": rul_hours,
        "rul_uncertainty_hours": rul_unc,
        "rul_disclaimer": rul_note,
        "top_contributors": top_contributors,
        "deviations": {k: round(v, 2) for k, v in deviations.items()},
        "model_version": MODEL_VERSION,
    }
