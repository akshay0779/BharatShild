"""Anomaly Alerts & Task Dispatch page."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from core.auth import has_permission, list_users
from core.database import get_alerts, list_equipment
from core.ui import render_shell_header, risk_badge_html, status_badge_html
from core.workflows import acknowledge_alert, create_maintenance_task, resolve_alert

render_shell_header("Anomaly Alerts & Triage Console", "BharatShild / ALERTS")

user = st.session_state["user"]
can_create_task = has_permission(user, "create_task")
can_assign_task = has_permission(user, "assign_task")
can_ack = has_permission(user, "acknowledge_alert")


@st.dialog("Create Maintenance Task from Alert")
def open_create_task_dialog(alert_obj: dict) -> None:
    users_list = list_users(user)
    if can_assign_task:
        assignee_options = ["Unassigned"] + [u["username"] for u in users_list]
    else:
        assignee_options = [user["username"], "Unassigned"]

    default_title = f"Inspect {alert_obj['asset_id']} — {alert_obj['fault_type'].replace('_', ' ').title()}"
    default_prio = alert_obj["severity"] if alert_obj["severity"] in ("CRITICAL", "HIGH", "MEDIUM", "LOW") else "HIGH"
    default_notes = (
        f"Triggered by Alert #{alert_obj['id']} ({alert_obj['timestamp']}). "
        f"AI Explanation: {alert_obj['explanation']} Suggested: {alert_obj['suggested_inspection']}"
    )

    with st.form("dialog_create_task_form"):
        t_title = st.text_input("Task Title", value=default_title)
        c1, c2 = st.columns(2)
        with c1:
            asset_opts = [a["id"] for a in list_equipment()]
            a_idx = asset_opts.index(alert_obj["asset_id"]) if alert_obj["asset_id"] in asset_opts else 0
            t_asset = st.selectbox("Asset", options=asset_opts, index=a_idx)
        with c2:
            prio_opts = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
            p_idx = prio_opts.index(default_prio)
            t_priority = st.selectbox("Priority", options=prio_opts, index=p_idx)

        c3, c4 = st.columns(2)
        with c3:
            t_assignee = st.selectbox("Assignee", options=assignee_options)
        with c4:
            t_due = st.date_input("Due Date", value=date.today() + timedelta(days=1))

        t_notes = st.text_area("Inspection Notes", value=default_notes, height=110)
        if st.form_submit_button("Save Maintenance Task", type="primary", width="stretch"):
            try:
                task_id = create_maintenance_task(
                    acting_user=user,
                    title=t_title,
                    asset_id=t_asset,
                    priority=t_priority,
                    assignee=t_assignee,
                    due_date=t_due.isoformat(),
                    notes=t_notes,
                    alert_id=alert_obj["id"],
                )
                st.toast(f"Maintenance task #{task_id} saved to SQLite.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


f_col1, f_col2, f_col3 = st.columns([2.4, 1.4, 1.0])
with f_col1:
    filter_tab = st.radio(
        "Filter Alerts",
        options=["All", "Critical", "High", "Medium", "Resolved"],
        horizontal=True,
        key="alerts_filter_tab",
    )
with f_col2:
    asset_filter = st.selectbox(
        "Asset Filter",
        options=["ALL"] + [a["id"] for a in list_equipment()],
        key="alerts_asset_filter",
    )
with f_col3:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("Refresh Alerts", width="stretch", key="alerts_refresh_btn"):
        st.rerun()

status_param = "resolved" if filter_tab == "Resolved" else None
sev_param = filter_tab.upper() if filter_tab in ("Critical", "High", "Medium") else None
asset_param = None if asset_filter == "ALL" else asset_filter

alerts = get_alerts(status_filter=status_param, severity_filter=sev_param, asset_id=asset_param, limit=150)

st.markdown(f"##### Alert Queue ({len(alerts)} records)")

if not alerts:
    st.info("No alerts match the selected filter criteria.")
else:
    tbl = pd.DataFrame(
        [
            {
                "ID": a["id"],
                "Asset": a["asset_id"],
                "Severity": a["severity"],
                "Time (UTC)": a["timestamp"],
                "Fault Type": a["fault_type"],
                "Affected Sensors": ", ".join(a.get("affected_sensors", [])) or "—",
                "Anomaly Score": round(float(a["anomaly_score"]), 3),
                "Status": a["status"].upper(),
                "AI Explanation": a["explanation"],
                "Suggested Inspection": a["suggested_inspection"],
            }
            for a in alerts
        ]
    )
    st.dataframe(tbl, width="stretch", hide_index=True, height=260)

    st.markdown("##### Triage & Action Cards")
    for a in alerts[:20]:
        sensors_str = ", ".join(a.get("affected_sensors", [])) or "N/A"
        with st.container():
            st.markdown(
                f"""
                <div class="fm-card" style="margin-bottom:8px;">
                    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">
                        <div>
                            <span style="font-weight:700; color:#27D8F2;">Alert #{a['id']}</span>
                            &nbsp;·&nbsp;<b>{a['asset_id']}</b>
                            &nbsp;·&nbsp;Fault: <b>{a['fault_type']}</b>
                            &nbsp;·&nbsp;<span style="color:#94A3B8; font-size:0.80rem;">{a['timestamp']}</span>
                        </div>
                        <div>{risk_badge_html(a['severity'])} {status_badge_html(a['status'])}</div>
                    </div>
                    <div style="font-size:0.84rem; color:#F1F5F9; margin-top:6px;">
                        <b>Affected Sensors:</b> {sensors_str} &nbsp;|&nbsp; <b>Anomaly Score:</b> {float(a['anomaly_score']):.3f}
                    </div>
                    <div style="font-size:0.83rem; color:#94A3B8; margin-top:4px;">
                        <b>AI Explanation:</b> {a['explanation']}
                    </div>
                    <div style="font-size:0.82rem; color:#27D8F2; margin-top:4px;">
                        <b>Suggested Inspection:</b> {a['suggested_inspection']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            ac1, ac2, ac3, _ = st.columns([1.4, 1.0, 1.0, 2.0])
            with ac1:
                if st.button(
                    "Create Maintenance Task",
                    key=f"al_create_task_{a['id']}",
                    disabled=not can_create_task,
                    width="stretch",
                ):
                    open_create_task_dialog(a)
            with ac2:
                if st.button(
                    "Acknowledge",
                    key=f"al_ack_{a['id']}",
                    disabled=(not can_ack or a["status"] != "open"),
                    width="stretch",
                ):
                    acknowledge_alert(user, a["id"])
                    st.toast(f"Alert #{a['id']} acknowledged.")
                    st.rerun()
            with ac3:
                if st.button(
                    "Resolve",
                    key=f"al_res_{a['id']}",
                    disabled=(not can_ack or a["status"] == "resolved"),
                    width="stretch",
                ):
                    resolve_alert(user, a["id"])
                    st.toast(f"Alert #{a['id']} resolved.")
                    st.rerun()
