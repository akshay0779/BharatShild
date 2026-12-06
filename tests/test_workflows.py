"""End-to-end workflow tests: maintenance lifecycle, reports, Demo Mode, and Streamlit AppTest."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from core.auth import authenticate_user
from core.database import (
    get_audit_logs,
    get_equipment,
    get_maintenance_history,
    get_maintenance_tasks,
    init_db,
)
from core.reports import generate_fleet_csv, generate_fleet_pdf
from core.simulator import FleetSimulator, inject_fault
from core.workflows import clear_fault_explicitly, create_maintenance_task, update_maintenance_task


@pytest.fixture()
def workflow_env(tmp_path: Path):
    db_file = tmp_path / "wf_test.db"
    models_dir = tmp_path / "models"
    init_db(db_file)
    sim = FleetSimulator(db_path=db_file, models_dir=models_dir, seed=99)
    sim.seed_initial_history(points_per_asset=6, step_seconds=15)
    admin = authenticate_user("admin", "admin123", db_path=db_file)
    manager = authenticate_user("manager", "manager123", db_path=db_file)
    tech = authenticate_user("tech", "tech123", db_path=db_file)
    viewer = authenticate_user("viewer", "viewer123", db_path=db_file)
    return db_file, sim, admin, manager, tech, viewer


def test_task_completion_does_not_auto_clear_fault(workflow_env) -> None:
    db_file, sim, admin, manager, tech, viewer = workflow_env

    # Inject bearing wear on PUMP-001
    inject_fault(admin, "PUMP-001", "bearing_wear", 0.85, db_path=db_file)
    step = sim.step_asset("PUMP-001")
    assert step is not None and step["alert_id"] is not None

    # Viewer cannot create task
    with pytest.raises(PermissionError):
        create_maintenance_task(
            viewer, "Unauthorized", "PUMP-001", "HIGH", "Unassigned", "2026-12-10", db_path=db_file
        )

    # Tech cannot assign task to another user
    with pytest.raises(PermissionError):
        create_maintenance_task(
            tech, "Inspect Pump", "PUMP-001", "HIGH", "manager", "2026-12-10", db_path=db_file
        )

    # Manager assigns task to tech
    task_id = create_maintenance_task(
        manager,
        title="Replace PUMP-001 Bearing Kit",
        asset_id="PUMP-001",
        priority="HIGH",
        assignee="tech",
        due_date=(date.today() + timedelta(days=1)).isoformat(),
        alert_id=step["alert_id"],
        db_path=db_file,
    )

    # Tech moves task to In Progress then Completed
    update_maintenance_task(tech, task_id, status="In Progress", db_path=db_file)
    update_maintenance_task(tech, task_id, status="Completed", notes="Bearing replaced.", db_path=db_file)

    tasks = get_maintenance_tasks(asset_id="PUMP-001", db_path=db_file)
    assert tasks[0]["status"] == "Completed"

    history = get_maintenance_history(asset_id="PUMP-001", db_path=db_file)
    assert any("Task Completed" in h["action_type"] for h in history)

    # CRITICAL CHECK: active_fault must STILL be bearing_wear until explicit clear
    eq_after_task = get_equipment("PUMP-001", db_path=db_file)
    assert eq_after_task["active_fault"] == "bearing_wear"

    # Explicit fault clear resets active_fault and writes audit log
    clear_fault_explicitly(tech, "PUMP-001", notes="Verified vibration nominal.", db_path=db_file)
    eq_cleared = get_equipment("PUMP-001", db_path=db_file)
    assert eq_cleared["active_fault"] == "none"

    audits = get_audit_logs(limit=20, db_path=db_file)
    assert any(a["action"] == "FAULT_CLEARED" and a["target_id"] == "PUMP-001" for a in audits)


def test_csv_and_pdf_reports(workflow_env) -> None:
    db_file, sim, _, _, _, viewer = workflow_env
    sim.step_all()

    csv_bytes = generate_fleet_csv(viewer, section="all", db_path=db_file)
    csv_text = csv_bytes.decode("utf-8")
    assert "GEN-001" in csv_text
    assert "Illustrative Estimate" in csv_text

    pdf_bytes = generate_fleet_pdf(viewer, db_path=db_file)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500


def test_all_pages_and_app_compile_cleanly() -> None:
    import py_compile

    root = Path(__file__).resolve().parent.parent
    targets = [
        root / "app.py",
        root / "pages" / "dashboard.py",
        root / "pages" / "digital_twin.py",
        root / "pages" / "analytics.py",
        root / "pages" / "alerts.py",
        root / "pages" / "maintenance.py",
        root / "pages" / "simulator.py",
        root / "pages" / "reports.py",
        root / "pages" / "settings.py",
    ]
    for path in targets:
        assert path.exists(), f"Missing page file: {path}"
        py_compile.compile(str(path), doraise=True)


def test_time_window_filters_and_all_fault_types(workflow_env) -> None:
    from core.database import get_recent_readings

    db_file, sim, admin, _, _, _ = workflow_env
    for fault in ["overheating", "high_vibration", "pressure_drop", "oil_leak", "bearing_wear"]:
        inject_fault(admin, "GEN-001", fault, 0.85, db_path=db_file)
        res = sim.step_asset("GEN-001")
        assert res is not None
        assert res["ml"]["is_anomalous"] is True
        clear_fault_explicitly(admin, "GEN-001", notes=f"Reset after {fault}", db_path=db_file)

    for mins in (1, 5, 15, 60):
        rows = get_recent_readings("GEN-001", minutes=mins, db_path=db_file)
        assert len(rows) >= 1


def test_demo_mode_sequence_end_to_end(tmp_path: Path, monkeypatch) -> None:
    from core.ui import _advance_demo_mode_tick, init_session_defaults
    import streamlit as st

    db_file = tmp_path / "demomode.db"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("FLEETMIND_DB_PATH", str(db_file))
    init_db(db_file)
    sim = FleetSimulator(db_path=db_file, models_dir=models_dir, seed=77)
    sim.seed_initial_history(points_per_asset=4, step_seconds=10)

    admin = authenticate_user("admin", "admin123", db_path=db_file)
    st.session_state.clear()
    init_session_defaults()
    st.session_state["user"] = admin
    st.session_state["demo_active"] = True
    st.session_state["demo_step"] = 0

    # Step through all stages: normal -> select GEN-001 -> overheat -> escalate -> alert -> task
    for _ in range(7):
        _advance_demo_mode_tick(sim)

    gen = get_equipment("GEN-001", db_path=db_file)
    assert gen is not None
    assert gen["active_fault"] == "overheating"
    assert gen["risk_level"] in {"HIGH", "CRITICAL"}
    tasks = get_maintenance_tasks(asset_id="GEN-001", db_path=db_file)
    assert len(tasks) >= 1
    assert "Demo" in tasks[0]["title"]

