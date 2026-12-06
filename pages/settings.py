"""System Settings, ML Model Management, and RBAC User Administration page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.auth import (
    ROLE_PERMISSIONS,
    change_own_password,
    create_user,
    has_permission,
    list_users,
    update_user_role,
)
from core.config import APP_VERSION, ASSET_TYPE_SPECS, MODELS_DIR
from core.database import get_audit_logs, get_db_path, list_equipment, log_audit
from core.ml_models import train_and_save_models
from core.ui import get_cached_model_metrics, open_add_machine_dialog, render_shell_header
from core.workflows import remove_equipment_asset

render_shell_header("Platform Settings & Access Control", "BharatShild / SETTINGS")

user = st.session_state["user"]
is_admin = has_permission(user, "manage_users")
can_manage_settings = has_permission(user, "manage_settings")

s1, s2 = st.columns(2)

with s1:
    st.markdown("##### Simulator & Telemetry Configuration")
    with st.container():
        interval = st.slider(
            "Telemetry Refresh Interval (seconds)",
            min_value=1.0,
            max_value=5.0,
            value=float(st.session_state.get("sim_interval_s", 1.5)),
            step=0.5,
            disabled=not can_manage_settings,
            key="settings_sim_interval",
        )
        if can_manage_settings and interval != st.session_state.get("sim_interval_s"):
            st.session_state["sim_interval_s"] = interval
            log_audit(
                user["username"],
                user["role"],
                "SETTINGS_UPDATED",
                "simulator",
                "interval",
                f"Set sim_interval_s={interval}",
            )
            st.success(f"Simulator interval updated to {interval:.1f}s.")

        st.markdown(
            f"""
            <div class="fm-card" style="margin-top:8px;">
                <div class="fm-kpi-label">Runtime Environment</div>
                <div style="font-size:0.84rem; color:#94A3B8; line-height:1.65;">
                    <b>Application Version:</b> {APP_VERSION}<br>
                    <b>SQLite Database:</b> <code>{get_db_path()}</code><br>
                    <b>Model Directory:</b> <code>{MODELS_DIR}</code><br>
                    <b>Data Mode:</b> 100% Offline Synthetic Simulation
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with s2:
    st.markdown("##### Machine Learning Pipeline")
    meta = get_cached_model_metrics()
    rf_m = meta["random_forest_metrics"]
    st.markdown(
        f"""
        <div class="fm-card">
            <div class="fm-kpi-label">Active Synthetic Models ({meta['model_version']})</div>
            <div style="font-size:0.84rem; color:#94A3B8; line-height:1.65;">
                <b>Anomaly Detector:</b> Scikit-learn Isolation Forest (normal-only fit)<br>
                <b>Failure Classifier:</b> Scikit-learn Random Forest<br>
                <b>Synthetic F1 / Precision / Recall:</b> {rf_m['f1']:.4f} / {rf_m['precision']:.4f} / {rf_m['recall']:.4f}<br>
                <b>Note:</b> {meta['disclaimer']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "Retrain Synthetic ML Models",
        disabled=not can_manage_settings,
        width="stretch",
        key="settings_retrain_btn",
    ):
        with st.spinner("Regenerating synthetic dataset and retraining IsolationForest + RandomForest..."):
            train_and_save_models()
            st.cache_resource.clear()
            st.cache_data.clear()
            log_audit(user["username"], user["role"], "MODELS_RETRAINED", "ml", meta["model_version"], "Retrained synthetic models.")
        st.success("Synthetic ML models retrained and cached.")
        st.rerun()

st.markdown("---")
st.markdown("##### Fleet Machine & Asset Registry")
all_fleet_eq = list_equipment()
eq_reg_df = pd.DataFrame(all_fleet_eq)[
    ["id", "name", "asset_type", "category", "location", "status", "operating_hours"]
]
eq_reg_df.columns = ["Asset ID", "Name", "3D Template", "Category", "Location", "Status", "Op Hours"]
st.dataframe(eq_reg_df, width="stretch", hide_index=True)

reg_c1, reg_c2, reg_c3 = st.columns([1.2, 1.5, 1.0])
can_manage_eq = has_permission(user, "manage_equipment")
with reg_c1:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("+ Add New Machine / Asset", type="primary", width="stretch", disabled=not can_manage_eq, key="settings_add_machine_btn"):
        open_add_machine_dialog(user)
with reg_c2:
    removable = [e["id"] for e in all_fleet_eq]
    rem_target = st.selectbox("Select Machine to Remove", options=removable, disabled=not can_manage_eq, key="settings_rem_machine_sel")
with reg_c3:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("Remove Machine", width="stretch", disabled=(not can_manage_eq or len(removable) <= 1), key="settings_rem_machine_btn"):
        try:
            remove_equipment_asset(user, rem_target)
            if st.session_state.get("selected_asset_id") == rem_target:
                st.session_state["selected_asset_id"] = [e["id"] for e in list_equipment()][0]
            st.toast(f"Removed machine {rem_target}.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

st.markdown("---")
st.markdown("##### Password & Security")
pw_col1, pw_col2 = st.columns([1.2, 1.3])
with pw_col1:
    with st.form("settings_change_password_form"):
        st.markdown(f"**Change Password for `{user['username']}`**")
        cur_pw = st.text_input("Current Password", type="password")
        new_pw = st.text_input("New Password (min 6 chars)", type="password")
        cfm_pw = st.text_input("Confirm New Password", type="password")
        if st.form_submit_button("Update Password", type="primary"):
            if new_pw != cfm_pw:
                st.error("New password and confirmation do not match.")
            else:
                try:
                    change_own_password(user, cur_pw, new_pw)
                    st.success("Password updated and hashed with bcrypt.")
                except Exception as exc:
                    st.error(str(exc))

with pw_col2:
    with st.expander("Demo Credentials Reference (Presenter Guide)", expanded=False):
        st.markdown(
            """
            <table style="width:100%; font-size:0.82rem; color:#F1F5F9; border-collapse:collapse;">
                <tr style="border-bottom:1px solid #25354A; color:#94A3B8;">
                    <th align="left" style="padding:4px 0;">Username</th>
                    <th align="left">Default Password</th>
                    <th align="left">Role</th>
                </tr>
                <tr><td><code>admin</code></td><td><code>admin123</code></td><td>Admin</td></tr>
                <tr><td><code>manager</code></td><td><code>manager123</code></td><td>Manager</td></tr>
                <tr><td><code>tech</code></td><td><code>tech123</code></td><td>Technician</td></tr>
                <tr><td><code>viewer</code></td><td><code>viewer123</code></td><td>Viewer</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")
st.markdown("##### Role-Based Access Control (RBAC) & User Accounts")

if not is_admin:
    st.info(
        f"Signed in as **{user['username']}** (role: `{user['role']}`). "
        "User creation and role administration require the `admin` role."
    )
    st.write("Your granted backend permissions:", sorted(ROLE_PERMISSIONS.get(user["role"], set())))
else:
    users = list_users(user)
    udf = pd.DataFrame(users)[["id", "username", "full_name", "role", "is_active", "created_at"]]
    udf.columns = ["ID", "Username", "Full Name", "Role", "Active", "Created (UTC)"]
    st.dataframe(udf, width="stretch", hide_index=True)

    u_col1, u_col2 = st.columns(2)
    with u_col1:
        st.markdown("###### Create User Account")
        with st.form("settings_create_user_form"):
            nu_user = st.text_input("Username")
            nu_name = st.text_input("Full Name")
            nu_pass = st.text_input("Password (min 6 chars)", type="password")
            nu_role = st.selectbox("Role", options=list(ROLE_PERMISSIONS.keys()), index=2)
            if st.form_submit_button("Create User", type="primary"):
                try:
                    uid = create_user(user, nu_user, nu_pass, nu_name, nu_role)
                    st.success(f"Created user '{nu_user}' (ID #{uid}).")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with u_col2:
        st.markdown("###### Update Existing User Role")
        with st.form("settings_update_role_form"):
            target_u = st.selectbox("Select User", options=[u["username"] for u in users])
            new_role = st.selectbox("New Role", options=list(ROLE_PERMISSIONS.keys()))
            is_act = st.checkbox("Account Active", value=True)
            if st.form_submit_button("Update Role"):
                try:
                    update_user_role(user, target_u, new_role, is_active=is_act)
                    st.success(f"Updated '{target_u}' -> role={new_role}, active={is_act}.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

if has_permission(user, "view_audit_logs"):
    st.markdown("---")
    st.markdown("##### Recent System Audit Trail")
    logs = get_audit_logs(limit=60)
    if logs:
        ldf = pd.DataFrame(logs)[["timestamp", "username", "role", "action", "target_type", "target_id", "details"]]
        ldf.columns = ["Timestamp (UTC)", "User", "Role", "Action", "Target", "Target ID", "Details"]
        st.dataframe(ldf, width="stretch", hide_index=True, height=240)
    else:
        st.info("No audit log entries recorded yet.")
