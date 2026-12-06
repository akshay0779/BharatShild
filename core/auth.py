"""Authentication and role-based access control (RBAC) for FLEETMIND AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bcrypt

from core.database import get_connection, log_audit, utc_now_iso

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {
        "view_fleet",
        "create_task",
        "update_task",
        "complete_task",
        "assign_task",
        "delete_task",
        "acknowledge_alert",
        "resolve_alert",
        "control_simulator",
        "clear_fault",
        "export_reports",
        "manage_users",
        "manage_settings",
        "manage_equipment",
        "view_audit_logs",
    },
    "manager": {
        "view_fleet",
        "create_task",
        "update_task",
        "complete_task",
        "assign_task",
        "acknowledge_alert",
        "resolve_alert",
        "control_simulator",
        "clear_fault",
        "export_reports",
        "manage_equipment",
        "view_audit_logs",
    },
    "technician": {
        "view_fleet",
        "create_task",
        "update_task",
        "complete_task",
        "acknowledge_alert",
        "resolve_alert",
        "control_simulator",
        "clear_fault",
        "export_reports",
    },
    "viewer": {
        "view_fleet",
        "export_reports",
    },
}


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def authenticate_user(
    username: str,
    password: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Validate credentials against SQLite users table and return safe user dict."""
    if not username or not password:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, full_name, role, is_active FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        if row is None or not row["is_active"]:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        user = {
            "id": row["id"],
            "username": row["username"],
            "full_name": row["full_name"],
            "role": row["role"],
        }
    log_audit(
        username=user["username"],
        role=user["role"],
        action="USER_LOGIN",
        target_type="user",
        target_id=user["username"],
        details="Authenticated via local bcrypt store.",
        db_path=db_path,
    )
    return user


def has_permission(user: dict[str, Any] | None, permission: str) -> bool:
    """Check whether the user object holds a given permission."""
    if not user:
        return False
    role = str(user.get("role", "")).lower()
    return permission in ROLE_PERMISSIONS.get(role, set())


def require_permission(user: dict[str, Any] | None, permission: str) -> None:
    """Enforce RBAC in backend functions; raise PermissionError if unauthorized."""
    if not user:
        raise PermissionError("Authentication required to perform this action.")
    if not has_permission(user, permission):
        raise PermissionError(
            f"Role '{user.get('role', 'unknown')}' does not have '{permission}' permission."
        )


def list_users(
    acting_user: dict[str, Any] | None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return user directory (admin can see all details; others get assignable usernames)."""
    require_permission(acting_user, "view_fleet")
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, username, full_name, role, is_active, created_at FROM users ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def create_user(
    acting_user: dict[str, Any] | None,
    username: str,
    password: str,
    full_name: str,
    role: str,
    db_path: str | Path | None = None,
) -> int:
    """Create a new user account (admin only)."""
    require_permission(acting_user, "manage_users")
    if role not in ROLE_PERMISSIONS:
        raise ValueError(f"Unsupported role: {role}")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO users (username, password_hash, full_name, role, is_active, created_at)
            VALUES (?, ?, ?, ?, 1, ?)
            """,
            (username.strip(), hash_password(password), full_name.strip(), role, utc_now_iso()),
        )
        new_id = int(cur.lastrowid)
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="USER_CREATED",
        target_type="user",
        target_id=username.strip(),
        details=f"Created user with role {role}",
        db_path=db_path,
    )
    return new_id


def update_user_role(
    acting_user: dict[str, Any] | None,
    target_username: str,
    new_role: str,
    is_active: bool = True,
    db_path: str | Path | None = None,
) -> None:
    """Update a user's role or active flag (admin only)."""
    require_permission(acting_user, "manage_users")
    if new_role not in ROLE_PERMISSIONS:
        raise ValueError(f"Unsupported role: {new_role}")
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET role = ?, is_active = ? WHERE username = ?",
            (new_role, 1 if is_active else 0, target_username),
        )
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="USER_UPDATED",
        target_type="user",
        target_id=target_username,
        details=f"Role={new_role}, active={is_active}",
        db_path=db_path,
    )


def change_own_password(
    acting_user: dict[str, Any] | None,
    current_password: str,
    new_password: str,
    db_path: str | Path | None = None,
) -> None:
    """Allow an authenticated user to change their own bcrypt-hashed password."""
    require_permission(acting_user, "view_fleet")
    if len(new_password) < 6:
        raise ValueError("New password must be at least 6 characters.")
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?",
            (acting_user["username"],),
        ).fetchone()
        if row is None or not verify_password(current_password, row["password_hash"]):
            raise ValueError("Current password is incorrect.")
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (hash_password(new_password), acting_user["username"]),
        )
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="PASSWORD_CHANGED",
        target_type="user",
        target_id=acting_user["username"],
        details="User updated their account password.",
        db_path=db_path,
    )
