"""Backend-enforced workflows for alerts, maintenance tasks, and fault clearing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.auth import has_permission, require_permission
from core.config import ASSET_TYPE_SPECS
from core.database import (
    delete_equipment_row,
    get_connection,
    get_equipment,
    insert_equipment_row,
    log_audit,
    utc_now_iso,
)

VALID_TASK_STATUSES = {"Open", "In Progress", "Completed"}
VALID_PRIORITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


def create_maintenance_task(
    acting_user: dict[str, Any] | None,
    title: str,
    asset_id: str,
    priority: str,
    assignee: str,
    due_date: str,
    notes: str = "",
    alert_id: int | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Create a maintenance task with RBAC validation."""
    require_permission(acting_user, "create_task")
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Task title cannot be empty.")
    if priority not in VALID_PRIORITIES:
        raise ValueError(f"Invalid priority: {priority}")

    clean_assignee = assignee.strip() or "Unassigned"
    # Technicians may assign to themselves or leave unassigned; assigning to others requires assign_task.
    if (
        clean_assignee not in {"Unassigned", acting_user["username"]}
        and not has_permission(acting_user, "assign_task")
    ):
        raise PermissionError(
            f"Role '{acting_user['role']}' cannot assign tasks to other users ('{clean_assignee}')."
        )

    now = utc_now_iso()
    with get_connection(db_path) as conn:
        asset_row = conn.execute("SELECT id FROM equipment WHERE id = ?", (asset_id,)).fetchone()
        if asset_row is None:
            raise ValueError(f"Unknown asset ID: {asset_id}")

        cur = conn.execute(
            """
            INSERT INTO maintenance_tasks (
                title, asset_id, alert_id, priority, assignee, due_date,
                status, notes, created_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Open', ?, ?, ?, ?)
            """,
            (
                clean_title,
                asset_id,
                alert_id,
                priority,
                clean_assignee,
                due_date.strip(),
                notes.strip(),
                acting_user["username"],
                now,
                now,
            ),
        )
        task_id = int(cur.lastrowid)

    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="TASK_CREATED",
        target_type="maintenance_task",
        target_id=str(task_id),
        details=f"Asset={asset_id}, priority={priority}, assignee={clean_assignee}",
        db_path=db_path,
    )
    return task_id


def update_maintenance_task(
    acting_user: dict[str, Any] | None,
    task_id: int,
    status: str | None = None,
    priority: str | None = None,
    assignee: str | None = None,
    due_date: str | None = None,
    notes: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Update a maintenance task. Completing a task records history but does NOT auto-clear faults."""
    require_permission(acting_user, "update_task")

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM maintenance_tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if existing is None:
            raise ValueError(f"Maintenance task {task_id} not found.")

        new_status = status if status is not None else existing["status"]
        if new_status not in VALID_TASK_STATUSES:
            raise ValueError(f"Invalid task status: {new_status}")

        new_priority = priority if priority is not None else existing["priority"]
        if new_priority not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority: {new_priority}")

        new_assignee = assignee.strip() if assignee is not None else existing["assignee"]
        if (
            new_assignee != existing["assignee"]
            and new_assignee not in {"Unassigned", acting_user["username"]}
            and not has_permission(acting_user, "assign_task")
        ):
            raise PermissionError(
                f"Role '{acting_user['role']}' cannot reassign tasks to '{new_assignee}'."
            )

        if new_status == "Completed" and existing["status"] != "Completed":
            require_permission(acting_user, "complete_task")

        new_due = due_date.strip() if due_date is not None else existing["due_date"]
        new_notes = notes.strip() if notes is not None else existing["notes"]
        now = utc_now_iso()
        completed_at = existing["completed_at"]
        if new_status == "Completed" and existing["status"] != "Completed":
            completed_at = now
        elif new_status != "Completed":
            completed_at = None

        conn.execute(
            """
            UPDATE maintenance_tasks
            SET status = ?, priority = ?, assignee = ?, due_date = ?,
                notes = ?, updated_at = ?, completed_at = ?
            WHERE id = ?
            """,
            (
                new_status,
                new_priority,
                new_assignee,
                new_due,
                new_notes,
                now,
                completed_at,
                task_id,
            ),
        )

        # Write maintenance history on completion, WITHOUT clearing active_fault on equipment.
        if new_status == "Completed" and existing["status"] != "Completed":
            eq = conn.execute(
                "SELECT operating_hours FROM equipment WHERE id = ?", (existing["asset_id"],)
            ).fetchone()
            op_hours = float(eq["operating_hours"]) if eq else 0.0
            conn.execute(
                """
                INSERT INTO maintenance_history (
                    task_id, asset_id, action_type, performed_by,
                    performed_at, notes, operating_hours_at_service
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    existing["asset_id"],
                    f"Task Completed: {existing['title']}",
                    acting_user["username"],
                    now,
                    new_notes or "Completed via Maintenance Kanban; awaiting explicit fault verification.",
                    op_hours,
                ),
            )
            conn.execute(
                "UPDATE equipment SET last_maintenance = ? WHERE id = ?",
                (now[:10], existing["asset_id"]),
            )

    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="TASK_UPDATED",
        target_type="maintenance_task",
        target_id=str(task_id),
        details=f"Status={new_status}, priority={new_priority}, assignee={new_assignee}",
        db_path=db_path,
    )


def delete_maintenance_task(
    acting_user: dict[str, Any] | None,
    task_id: int,
    db_path: str | Path | None = None,
) -> None:
    """Delete a maintenance task (admin only)."""
    require_permission(acting_user, "delete_task")
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM maintenance_tasks WHERE id = ?", (task_id,))
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="TASK_DELETED",
        target_type="maintenance_task",
        target_id=str(task_id),
        details="Deleted maintenance task.",
        db_path=db_path,
    )


def acknowledge_alert(
    acting_user: dict[str, Any] | None,
    alert_id: int,
    db_path: str | Path | None = None,
) -> None:
    """Acknowledge an open anomaly alert."""
    require_permission(acting_user, "acknowledge_alert")
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE anomaly_events SET status = 'acknowledged' WHERE id = ? AND status = 'open'",
            (alert_id,),
        )
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="ALERT_ACKNOWLEDGED",
        target_type="anomaly_event",
        target_id=str(alert_id),
        details="Alert acknowledged by operator.",
        db_path=db_path,
    )


def resolve_alert(
    acting_user: dict[str, Any] | None,
    alert_id: int,
    db_path: str | Path | None = None,
) -> None:
    """Explicitly mark an anomaly alert as resolved."""
    require_permission(acting_user, "resolve_alert")
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE anomaly_events
            SET status = 'resolved', resolved_at = ?, resolved_by = ?
            WHERE id = ?
            """,
            (now, acting_user["username"], alert_id),
        )
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="ALERT_RESOLVED",
        target_type="anomaly_event",
        target_id=str(alert_id),
        details="Alert explicitly resolved.",
        db_path=db_path,
    )


def clear_fault_explicitly(
    acting_user: dict[str, Any] | None,
    asset_id: str,
    notes: str = "",
    db_path: str | Path | None = None,
) -> None:
    """Explicitly clear an active fault on an asset, resolve open alerts, and record audit trail."""
    require_permission(acting_user, "clear_fault")
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        eq = conn.execute("SELECT * FROM equipment WHERE id = ?", (asset_id,)).fetchone()
        if eq is None:
            raise ValueError(f"Unknown asset ID: {asset_id}")
        prev_fault = eq["active_fault"]
        prev_sev = eq["fault_severity"]
        conn.execute(
            """
            UPDATE equipment
            SET active_fault = 'none',
                fault_severity = 0.0,
                status = CASE WHEN status = 'maintenance' THEN 'online' ELSE status END
            WHERE id = ?
            """,
            (asset_id,),
        )
        conn.execute(
            """
            UPDATE anomaly_events
            SET status = 'resolved', resolved_at = ?, resolved_by = ?
            WHERE asset_id = ? AND status IN ('open', 'acknowledged')
            """,
            (now, acting_user["username"], asset_id),
        )
        conn.execute(
            """
            INSERT INTO maintenance_history (
                task_id, asset_id, action_type, performed_by,
                performed_at, notes, operating_hours_at_service
            ) VALUES (NULL, ?, 'Fault Cleared / Normal Mode Restored', ?, ?, ?, ?)
            """,
            (
                asset_id,
                acting_user["username"],
                now,
                notes.strip() or f"Explicit fault clear from '{prev_fault}' (severity {prev_sev:.2f}).",
                float(eq["operating_hours"]),
            ),
        )

    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="FAULT_CLEARED",
        target_type="equipment",
        target_id=asset_id,
        details=f"Cleared fault '{prev_fault}' (severity {prev_sev:.2f}); open alerts resolved.",
        db_path=db_path,
    )


def add_equipment_asset(
    acting_user: dict[str, Any] | None,
    asset_id: str,
    name: str,
    asset_type: str,
    category: str,
    location: str,
    operating_hours: float = 0.0,
    baselines: dict[str, dict[str, float]] | None = None,
    db_path: str | Path | None = None,
) -> str:
    """Register a new machine/asset in SQLite with RBAC validation."""
    require_permission(acting_user, "manage_equipment")
    clean_id = asset_id.strip().upper().replace(" ", "-")
    clean_name = name.strip()
    if not clean_id or len(clean_id) < 2:
        raise ValueError("Asset ID must be at least 2 characters (e.g., TURB-001).")
    if not clean_name:
        raise ValueError("Machine name cannot be empty.")
    if asset_type not in ASSET_TYPE_SPECS:
        raise ValueError(f"Unsupported machine type: {asset_type}")
    if get_equipment(clean_id, db_path=db_path) is not None:
        raise ValueError(f"Asset ID '{clean_id}' already exists.")

    spec = ASSET_TYPE_SPECS[asset_type]
    clean_cat = category.strip() or spec["default_category"]
    clean_loc = location.strip() or "Plant Floor"

    insert_equipment_row(
        asset_id=clean_id,
        name=clean_name,
        asset_type=asset_type,
        category=clean_cat,
        location=clean_loc,
        operating_hours=operating_hours,
        baselines=baselines or spec["baselines"],
        db_path=db_path,
    )
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="EQUIPMENT_ADDED",
        target_type="equipment",
        target_id=clean_id,
        details=f"Added {clean_name} (type={asset_type}, location={clean_loc})",
        db_path=db_path,
    )
    return clean_id


def remove_equipment_asset(
    acting_user: dict[str, Any] | None,
    asset_id: str,
    db_path: str | Path | None = None,
) -> None:
    """Remove a machine/asset from SQLite (RBAC enforced)."""
    require_permission(acting_user, "manage_equipment")
    eq = get_equipment(asset_id, db_path=db_path)
    if eq is None:
        raise ValueError(f"Asset '{asset_id}' not found.")
    delete_equipment_row(asset_id, db_path=db_path)
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="EQUIPMENT_REMOVED",
        target_type="equipment",
        target_id=asset_id,
        details=f"Removed machine {eq['name']}",
        db_path=db_path,
    )
