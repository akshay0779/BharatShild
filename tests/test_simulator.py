"""Simulator, fault injection, alert generation, and 3D Digital Twin tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.auth import authenticate_user
from core.database import (
    get_alerts,
    get_equipment,
    get_latest_reading,
    get_recent_readings,
    init_db,
)
from core.simulator import FleetSimulator, inject_fault
from core.twin import EFFECT_MODES, build_digital_twin_figure, get_component_health_breakdown


@pytest.fixture()
def sim_env(tmp_path: Path):
    db_file = tmp_path / "sim_test.db"
    models_dir = tmp_path / "models"
    init_db(db_file)
    sim = FleetSimulator(db_path=db_file, models_dir=models_dir, seed=123)
    admin = authenticate_user("admin", "admin123", db_path=db_file)
    viewer = authenticate_user("viewer", "viewer123", db_path=db_file)
    return db_file, sim, admin, viewer


def test_simulation_generates_readings_for_all_assets(sim_env) -> None:
    db_file, sim, _, _ = sim_env
    seeded = sim.seed_initial_history(points_per_asset=6, step_seconds=10)
    assert seeded == 30
    readings = get_recent_readings("GEN-001", limit=20, db_path=db_file)
    assert len(readings) == 6
    assert all(r["is_simulated"] == 1 for r in readings)


def test_fault_injection_triggers_alert_and_3d_update(sim_env) -> None:
    db_file, sim, admin, viewer = sim_env
    sim.seed_initial_history(points_per_asset=4, step_seconds=10)

    # Viewer blocked from injecting fault
    with pytest.raises(PermissionError):
        inject_fault(viewer, "GEN-001", "overheating", 0.85, db_path=db_file)

    # Admin injects severe overheating on GEN-001
    inject_fault(admin, "GEN-001", "overheating", 0.90, db_path=db_file)
    res = sim.step_asset("GEN-001")
    assert res is not None
    assert res["ml"]["is_anomalous"] is True
    assert res["ml"]["risk_level"] in {"HIGH", "CRITICAL"}
    assert res["alert_id"] is not None

    alerts = get_alerts(asset_id="GEN-001", db_path=db_file)
    assert len(alerts) >= 1
    assert alerts[0]["fault_type"] == "overheating"

    # Verify 3D Digital Twin marks cooling_system as critical and adds alert marker trace
    asset = get_equipment("GEN-001", db_path=db_file)
    latest = get_latest_reading("GEN-001", db_path=db_file)
    breakdown = get_component_health_breakdown(asset, latest)
    cooling = next(c for c in breakdown if c["id"] == "cooling_system")
    assert cooling["status"] == "critical"

    fig, _ = build_digital_twin_figure(asset, latest)
    trace_types = [tr.type for tr in fig.data]
    assert "mesh3d" in trace_types
    assert "scatter3d" in trace_types  # Alert beacon present


def test_distinct_3d_models_render_for_all_asset_types(sim_env) -> None:
    db_file, sim, _, _ = sim_env
    sim.step_all()
    for asset_id in ["GEN-001", "PUMP-001", "COMP-001", "ENG-001"]:
        asset = get_equipment(asset_id, db_path=db_file)
        latest = get_latest_reading(asset_id, db_path=db_file)
        for mode in EFFECT_MODES:
            fig, breakdown = build_digital_twin_figure(asset, latest, effect_mode=mode)
            assert len(breakdown) >= 6
            assert len(fig.data) >= len(breakdown) + 3


def test_dynamic_custom_machine_types_end_to_end(sim_env) -> None:
    from core.workflows import add_equipment_asset, remove_equipment_asset

    db_file, sim, admin, viewer = sim_env
    with pytest.raises(PermissionError):
        add_equipment_asset(viewer, "TURB-001", "Turbine 001", "turbine", "Power", "Hall E", db_path=db_file)

    for aid, atype in [
        ("TURB-001", "turbine"),
        ("XFMR-001", "transformer"),
        ("CHIL-001", "hvac_chiller"),
        ("CNC-001", "cnc_machine"),
    ]:
        created_id = add_equipment_asset(
            admin, aid, f"Custom {atype}", atype, "Custom", "Bay E", operating_hours=50.0, db_path=db_file
        )
        assert created_id == aid
        n = sim.seed_single_asset_history(aid, points=5, step_seconds=10)
        assert n == 5
        res = sim.step_asset(aid)
        assert res is not None
        asset = get_equipment(aid, db_path=db_file)
        latest = get_latest_reading(aid, db_path=db_file)
        fig, breakdown = build_digital_twin_figure(asset, latest, effect_mode="CAD Metallic")
        assert len(breakdown) >= 5
        assert len(fig.data) >= len(breakdown) + 3

    remove_equipment_asset(admin, "CNC-001", db_path=db_file)
    assert get_equipment("CNC-001", db_path=db_file) is None
