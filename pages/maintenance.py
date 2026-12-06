"""Maintenance Kanban Board, Fault Verification, and Service History page."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from core.auth import has_permission, list_users
from core.database import (
    get_audit_logs,
    get_maintenance_history,
    get_maintenance_tasks,
    get_spare_parts,
    list_equipment,
)
from core.ui import advance_simulator_if_due, render_shell_header, risk_badge_html
from core.workflows import (
    clear_fault_explicitly,
    create_maintenance_task,
    delete_maintenance_task,
    update_maintenance_task,
)

render_shell_header("Maintenance Kanban & Service Records", "BharatShild / MAINTENANCE")

user = st.session_state["user"]
can_create = has_permission(user, "create_task")
can_update = has_permission(user, "update_task")
can_assign = has_permission(user, "assign_task")
can_delete = has_permission(user, "delete_task")
can_clear_fault = has_permission(user, "clear_fault")

users_list = list_users(user)
if can_assign:
    assignee_options = ["Unassigned"] + [u["username"] for u in users_list]
else:
    assignee_options = [user["username"], "Unassigned"]

# Top section: Explicit Fault Clearance Alert Banner if any asset has an active fault
equipment = list_equipment()
faulted_assets = [eq for eq in equipment if eq["active_fault"] != "none"]
if faulted_assets:
    st.markdown(
        """
        <div class="fm-disclaimer-box" style="border-left-color:#EF4444;">
            <b>Active Fault Notice:</b> Completing a maintenance task logs service history but does
            <b>not</b> automatically clear an equipment fault. Verify repair and trigger an explicit
            fault-clear / normal-mode action below.
        </div>
        """,
        unsafe_allow_html=True,
    )
    fcols = st.columns(len(faulted_assets))
    for idx, eq in enumerate(faulted_assets):
        with fcols[idx]:
            st.markdown(
                f"""
                <div class="fm-card" style="border-color:rgba(239,68,68,0.5);">
                    <div style="font-weight:700; color:#EF4444;">{eq['id']} — {eq['active_fault']}</div>
                    <div style="font-size:0.78rem; color:#94A3B8;">Severity: {float(eq['fault_severity']):.2f} · Risk: {eq['risk_level']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"Clear Fault ({eq['id']})",
                key=f"maint_clr_fault_{eq['id']}",
                disabled=not can_clear_fault,
                width="stretch",
            ):
                clear_fault_explicitly(user, eq["id"], notes="Explicit verification from Maintenance Board.")
                advance_simulator_if_due(force=True)
                st.success(f"Fault explicitly cleared on {eq['id']} and audit trail updated.")
                st.rerun()

# Create New Maintenance Task Expander
with st.expander("Create New Maintenance Task", expanded=False):
    if not can_create:
        st.warning("Your role is read-only and cannot create maintenance tasks.")
    else:
        with st.form("maint_new_task_form"):
            c1, c2, c3 = st.columns([2.0, 1.0, 1.0])
            with c1:
                new_title = st.text_input("Task Title", placeholder="e.g., Inspect GEN-001 radiator cooling fan")
            with c2:
                new_asset = st.selectbox("Asset", options=[a["id"] for a in equipment])
            with c3:
                new_priority = st.selectbox("Priority", options=["CRITICAL", "HIGH", "MEDIUM", "LOW"], index=1)

            c4, c5 = st.columns(2)
            with c4:
                new_assignee = st.selectbox("Assignee", options=assignee_options)
            with c5:
                new_due = st.date_input("Due Date", value=date.today() + timedelta(days=2))

            new_notes = st.text_area("Notes / Work Instructions")
            if st.form_submit_button("Create Task", type="primary"):
                try:
                    tid = create_maintenance_task(
                        acting_user=user,
                        title=new_title,
                        asset_id=new_asset,
                        priority=new_priority,
                        assignee=new_assignee,
                        due_date=new_due.isoformat(),
                        notes=new_notes,
                    )
                    st.success(f"Created maintenance task #{tid}.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

st.markdown("##### Maintenance Kanban Board")
tasks = get_maintenance_tasks()
columns_cfg = [
    ("Open", "#F5A623"),
    ("In Progress", "#27D8F2"),
    ("Completed", "#22C55E"),
]

k_cols = st.columns(3, gap="medium")
for col_idx, (status_name, accent) in enumerate(columns_cfg):
    col_tasks = [t for t in tasks if t["status"] == status_name]
    with k_cols[col_idx]:
        st.markdown(
            f'<div class="fm-kanban-header" style="border-left:3px solid {accent};">'
            f'{status_name} ({len(col_tasks)})</div>',
            unsafe_allow_html=True,
        )
        if not col_tasks:
            st.caption("No tasks in this column.")
        for t in col_tasks:
            with st.container():
                st.markdown(
                    f"""
                    <div class="fm-card" style="margin-bottom:6px; padding:12px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.78rem; color:#27D8F2; font-weight:700;">#{t['id']} · {t['asset_id']}</span>
                            {risk_badge_html(t['priority'])}
                        </div>
                        <div style="font-weight:700; font-size:0.92rem; color:#F1F5F9; margin:4px 0;">{t['title']}</div>
                        <div style="font-size:0.78rem; color:#94A3B8;">
                            Assignee: <b>{t['assignee']}</b> · Due: {t['due_date']}
                        </div>
                        <div style="font-size:0.78rem; color:#94A3B8; margin-top:4px;">{t['notes'] or 'No notes.'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if can_update:
                    with st.expander(f"Edit / Move Task #{t['id']}", expanded=False):
                        statuses = ["Open", "In Progress", "Completed"]
                        new_st = st.selectbox(
                            "Status",
                            options=statuses,
                            index=statuses.index(t["status"]),
                            key=f"tk_st_{t['id']}",
                        )
                        prios = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
                        new_pr = st.selectbox(
                            "Priority",
                            options=prios,
                            index=prios.index(t["priority"]),
                            key=f"tk_pr_{t['id']}",
                        )
                        if can_assign:
                            as_opts = list(dict.fromkeys(assignee_options + [t["assignee"]]))
                            new_as = st.selectbox(
                                "Assignee",
                                options=as_opts,
                                index=as_opts.index(t["assignee"]),
                                key=f"tk_as_{t['id']}",
                            )
                        else:
                            new_as = t["assignee"]
                        new_nt = st.text_area("Notes", value=t["notes"], key=f"tk_nt_{t['id']}")
                        b_up, b_del = st.columns(2)
                        with b_up:
                            if st.button("Save", key=f"tk_save_{t['id']}", width="stretch"):
                                try:
                                    update_maintenance_task(
                                        acting_user=user,
                                        task_id=t["id"],
                                        status=new_st,
                                        priority=new_pr,
                                        assignee=new_as,
                                        notes=new_nt,
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(str(exc))
                        with b_del:
                            if st.button(
                                "Delete",
                                key=f"tk_del_{t['id']}",
                                disabled=not can_delete,
                                width="stretch",
                            ):
                                delete_maintenance_task(user, t["id"])
                                st.rerun()

st.markdown("---")
tab_hist, tab_parts, tab_audit = st.tabs(["Maintenance History", "Spare Parts Inventory", "Audit Trail"])
with tab_hist:
    hist = get_maintenance_history(limit=100)
    if hist:
        hdf = pd.DataFrame(hist)[
            ["id", "task_id", "asset_id", "action_type", "performed_by", "performed_at", "operating_hours_at_service", "notes"]
        ]
        hdf.columns = ["ID", "Task ID", "Asset", "Action", "Performed By", "Timestamp (UTC)", "Op Hours", "Notes"]
        st.dataframe(hdf, width="stretch", hide_index=True)
    else:
        st.info("No maintenance history records found.")

with tab_parts:
    parts = get_spare_parts()
    pdf = pd.DataFrame(parts)[
        ["part_number", "name", "asset_type", "quantity_in_stock", "reorder_level", "unit_cost", "location"]
    ]
    pdf.columns = ["Part #", "Description", "Asset Type", "In Stock", "Reorder Level", "Unit Cost ($)", "Location"]
    st.dataframe(pdf, width="stretch", hide_index=True)

with tab_audit:
    if has_permission(user, "view_audit_logs"):
        logs = get_audit_logs(limit=100)
        if logs:
            ldf = pd.DataFrame(logs)[["timestamp", "username", "role", "action", "target_type", "target_id", "details"]]
            ldf.columns = ["Timestamp (UTC)", "User", "Role", "Action", "Target Type", "Target ID", "Details"]
            st.dataframe(ldf, width="stretch", hide_index=True)
        else:
            st.info("No audit entries yet.")
    else:
        st.info("Audit log view is restricted to Admin and Manager roles.")
