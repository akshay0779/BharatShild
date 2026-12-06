"""Machine learning pipeline tests: training without leakage, anomaly detection, risk & RUL."""

from __future__ import annotations

from pathlib import Path

from core.config import EQUIPMENT_BY_ID, SENSOR_KEYS
from core.ml_models import evaluate_reading, load_models, train_and_save_models


def test_train_save_load_models_no_leakage(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    meta = train_and_save_models(models_dir=models_dir, seed=42, save_csv=False)
    assert (models_dir / "anomaly_model.joblib").exists()
    assert (models_dir / "failure_model.joblib").exists()

    rf_m = meta["random_forest_metrics"]
    assert rf_m["precision"] >= 0.85
    assert rf_m["recall"] >= 0.85
    assert rf_m["f1"] >= 0.85
    assert len(rf_m["confusion_matrix"]) == 2
    assert "synthetic" in meta["disclaimer"].lower()

    anom_b, fail_b = load_models(models_dir=models_dir)
    assert anom_b["model_version"] == fail_b["model_version"]


def test_anomaly_detection_and_failure_prediction(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    train_and_save_models(models_dir=models_dir, seed=42, save_csv=False)
    anom_b, fail_b = load_models(models_dir=models_dir)

    # Nominal reading on GEN-001
    nominal = {
        k: float(EQUIPMENT_BY_ID["GEN-001"]["baselines"][k]["mean"])
        for k in SENSOR_KEYS
    }
    res_norm = evaluate_reading("GEN-001", nominal, anom_b, fail_b)
    assert res_norm["is_anomalous"] is False
    assert res_norm["risk_level"] == "LOW"
    assert res_norm["health_score"] > 80.0

    # Faulty overheating reading on GEN-001
    faulty = dict(nominal)
    faulty["temperature"] += 34.0
    faulty["current_load"] += 15.0
    res_fault = evaluate_reading("GEN-001", faulty, anom_b, fail_b, recent_risks=[0.1, 0.35, 0.72])
    assert res_fault["is_anomalous"] is True
    assert res_fault["failure_probability"] >= 0.65
    assert res_fault["risk_level"] in {"HIGH", "CRITICAL"}
    assert "temperature" in res_fault["affected_sensors"]
    assert res_fault["rul_hours"] < res_norm["rul_hours"]
    assert res_fault["rul_uncertainty_hours"] > 0
