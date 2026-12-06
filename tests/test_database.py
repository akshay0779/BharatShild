"""Database schema, seeding, authentication, and RBAC permission tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.auth import authenticate_user, change_own_password, create_user, require_permission
from core.database import get_fleet_kpis, init_db, list_equipment


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_fleetmind.db"
    init_db(db_file)
    return db_file


def test_db_schema_and_indexes(temp_db: Path) -> None:
    conn = sqlite3.connect(str(temp_db))
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    expected_tables = {
        "users",
        "equipment",
        "sensor_readings",
        "predictions",
        "anomaly_events",
        "maintenance_tasks",
        "maintenance_history",
        "spare_parts",
        "audit_logs",
    }
    assert expected_tables.issubset(tables)

    indexes = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
    }
    assert "idx_sensor_readings_asset_ts" in indexes
    assert "idx_maintenance_tasks_status" in indexes
    conn.close()


def test_seeded_equipment_and_kpis(temp_db: Path) -> None:
    eq = list_equipment(db_path=temp_db)
    assert len(eq) == 5
    assert {e["id"] for e in eq} == {"GEN-001", "GEN-002", "PUMP-001", "COMP-001", "ENG-001"}
    kpis = get_fleet_kpis(db_path=temp_db)
    assert kpis["total_assets"] == 5
    assert kpis["online_assets"] == 5


def test_demo_logins_and_password_hashing(temp_db: Path) -> None:
    for uname, pwd, expected_role in [
        ("admin", "admin123", "admin"),
        ("manager", "manager123", "manager"),
        ("tech", "tech123", "technician"),
        ("viewer", "viewer123", "viewer"),
    ]:
        user = authenticate_user(uname, pwd, db_path=temp_db)
        assert user is not None
        assert user["role"] == expected_role

    assert authenticate_user("admin", "wrongpass", db_path=temp_db) is None
    assert authenticate_user("nonexistent", "admin123", db_path=temp_db) is None


def test_role_permissions_enforced_in_backend(temp_db: Path) -> None:
    admin = authenticate_user("admin", "admin123", db_path=temp_db)
    manager = authenticate_user("manager", "manager123", db_path=temp_db)
    tech = authenticate_user("tech", "tech123", db_path=temp_db)
    viewer = authenticate_user("viewer", "viewer123", db_path=temp_db)

    # Viewer cannot mutate anything
    with pytest.raises(PermissionError):
        require_permission(viewer, "create_task")
    with pytest.raises(PermissionError):
        require_permission(viewer, "control_simulator")

    # Tech cannot manage users or assign tasks to others
    with pytest.raises(PermissionError):
        create_user(tech, "newuser", "secret12", "New User", "viewer", db_path=temp_db)

    # Manager cannot manage users
    with pytest.raises(PermissionError):
        create_user(manager, "newuser", "secret12", "New User", "viewer", db_path=temp_db)

    # Admin can create user
    uid = create_user(admin, "newtech", "secret12", "New Tech", "technician", db_path=temp_db)
    assert uid > 0

    # User can change own password via Password & Security workflow
    change_own_password(viewer, "viewer123", "viewerNew99", db_path=temp_db)
    assert authenticate_user("viewer", "viewer123", db_path=temp_db) is None
    assert authenticate_user("viewer", "viewerNew99", db_path=temp_db) is not None
